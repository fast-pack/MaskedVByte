/*
 * Native AArch64 NEON decoder for classic Masked VByte.
 * Same on-disk format as the SSE decoder: standard VByte, high bit = continue.
 */
#include "varintdecode.h"
#include "varintdecode_tables.h"

#include <arm_neon.h>
#include <stdint.h>

static inline int read_int(const uint8_t *in, uint32_t *out) {
	*out = in[0] & 0x7F;
	if (in[0] < 128) {
		return 1;
	}
	*out = ((in[1] & 0x7FU) << 7) | *out;
	if (in[1] < 128) {
		return 2;
	}
	*out = ((in[2] & 0x7FU) << 14) | *out;
	if (in[2] < 128) {
		return 3;
	}
	*out = ((in[3] & 0x7FU) << 21) | *out;
	if (in[3] < 128) {
		return 4;
	}
	*out = ((in[4] & 0x7FU) << 28) | *out;
	return 5;
}

static inline int read_int_delta(const uint8_t *in, uint32_t *out, uint32_t *prev) {
	int n = read_int(in, out);
	*prev += *out;
	*out = *prev;
	return n;
}

static size_t decode_scalar_range(const uint8_t *in, uint32_t *out, uint64_t count,
                                  uint64_t length, size_t consumed) {
	for (; count < length; ++count) {
		const uint8_t *p = in + consumed;
		uint32_t value = p[0] & 0x7Fu;
		if (p[0] < 128) {
			out[count] = value;
			consumed += 1;
			continue;
		}
		value |= (p[1] & 0x7Fu) << 7;
		if (p[1] < 128) {
			out[count] = value;
			consumed += 2;
			continue;
		}
		value |= (p[2] & 0x7Fu) << 14;
		if (p[2] < 128) {
			out[count] = value;
			consumed += 3;
			continue;
		}
		value |= (p[3] & 0x7Fu) << 21;
		if (p[3] < 128) {
			out[count] = value;
			consumed += 4;
			continue;
		}
		out[count] = value | ((uint32_t)p[4] << 28);
		consumed += 5;
	}
	return consumed;
}

static size_t decode_scalar_range_delta(const uint8_t *in, uint32_t *out, uint64_t count,
                                        uint64_t length, size_t consumed, uint32_t prev) {
	for (; count < length; ++count) {
		const uint8_t *p = in + consumed;
		uint32_t value = p[0] & 0x7Fu;
		if (p[0] < 128) {
			prev += value;
			out[count] = prev;
			consumed += 1;
			continue;
		}
		value |= (p[1] & 0x7Fu) << 7;
		if (p[1] < 128) {
			prev += value;
			out[count] = prev;
			consumed += 2;
			continue;
		}
		value |= (p[2] & 0x7Fu) << 14;
		if (p[2] < 128) {
			prev += value;
			out[count] = prev;
			consumed += 3;
			continue;
		}
		value |= (p[3] & 0x7Fu) << 21;
		if (p[3] < 128) {
			prev += value;
			out[count] = prev;
			consumed += 4;
			continue;
		}
		prev += value | ((uint32_t)p[4] << 28);
		out[count] = prev;
		consumed += 5;
	}
	return consumed;
}

static inline uint8x16_t load16(const uint8_t *in) {
	return vld1q_u8(in);
}

static inline int all_one_byte(uint8x16_t v) {
	return vmaxvq_u8(v) < 128;
}

static const int8_t kMaskShifts[16] = {0, 1, 2, 3, 4, 5, 6, 7,
                                      0, 1, 2, 3, 4, 5, 6, 7};

static inline uint32_t continuation_mask(uint8x16_t v) {
	uint8x16_t placed = vshlq_u8(vshrq_n_u8(v, 7), vld1q_s8(kMaskShifts));
	return (uint32_t)vaddv_u8(vget_low_u8(placed)) |
	       ((uint32_t)vaddv_u8(vget_high_u8(placed)) << 8);
}

static inline void store_u32x4(uint32_t *out, uint32x4_t v) {
	vst1q_u32(out, v);
}

static inline void decode_16_one_byte(uint8x16_t v, uint32_t *out) {
	uint16x8_t lo = vmovl_u8(vget_low_u8(v));
	uint16x8_t hi = vmovl_u8(vget_high_u8(v));
	store_u32x4(out + 0, vmovl_u16(vget_low_u16(lo)));
	store_u32x4(out + 4, vmovl_u16(vget_high_u16(lo)));
	store_u32x4(out + 8, vmovl_u16(vget_low_u16(hi)));
	store_u32x4(out + 12, vmovl_u16(vget_high_u16(hi)));
}

static inline uint32x4_t prefix_sum4_vec(uint32x4_t curr, uint32x4_t prev) {
	uint32x4_t zero = vdupq_n_u32(0);
	curr = vaddq_u32(curr, vextq_u32(zero, curr, 3));
	curr = vaddq_u32(curr, vextq_u32(zero, curr, 2));
	return vaddq_u32(curr, vdupq_laneq_u32(prev, 3));
}

static inline uint32x4_t prefix_sum4(uint32x4_t curr, uint32_t prev) {
	return prefix_sum4_vec(curr, vdupq_n_u32(prev));
}

static inline uint32x4_t prefix_sum2(uint32x4_t curr, uint32_t prev) {
	uint32_t a = vgetq_lane_u32(curr, 0) + prev;
	uint32_t b = vgetq_lane_u32(curr, 1) + a;
	return vsetq_lane_u32(b, vsetq_lane_u32(a, curr, 0), 1);
}

static inline uint32x4_t decode_16_one_byte_delta_vec(uint8x16_t v, uint32_t *out,
                                                     uint32x4_t prev) {
	uint16x8_t lo = vmovl_u8(vget_low_u8(v));
	uint16x8_t hi = vmovl_u8(vget_high_u8(v));
	prev = prefix_sum4_vec(vmovl_u16(vget_low_u16(lo)), prev);
	store_u32x4(out + 0, prev);
	prev = prefix_sum4_vec(vmovl_u16(vget_high_u16(lo)), prev);
	store_u32x4(out + 4, prev);
	prev = prefix_sum4_vec(vmovl_u16(vget_low_u16(hi)), prev);
	store_u32x4(out + 8, prev);
	prev = prefix_sum4_vec(vmovl_u16(vget_high_u16(hi)), prev);
	store_u32x4(out + 12, prev);
	return prev;
}

static inline void decode_16_one_byte_delta(uint8x16_t v, uint32_t *out, uint32_t *prev) {
	uint32x4_t last = decode_16_one_byte_delta_vec(v, out, vdupq_n_u32(*prev));
	*prev = vgetq_lane_u32(last, 3);
}

static inline uint8x16_t shuffle_bytes(uint8x16_t v, uint8_t index) {
	uint8x16_t ctrl = vld1q_u8((const uint8_t *)(vectorsrawbytes + (index * 16)));
	return vqtbl1q_u8(v, ctrl);
}

static inline void decode_six_short(uint8x16_t shuffled, uint32x4_t *first4, uint32x4_t *last2) {
	/* The shuffle table packs six values into 32-bit lanes: the first four
	 * integers sit in the low 16 bits, and integers 5 and 6 sit in the high
	 * 16 bits of the first two lanes. */
	uint16x8_t words = vreinterpretq_u16_u8(shuffled);
	uint16x8_t low = vandq_u16(words, vdupq_n_u16(0x007F));
	uint16x8_t high = vandq_u16(words, vdupq_n_u16(0x7F00));
	uint32x4_t packed = vreinterpretq_u32_u16(vorrq_u16(low, vshrq_n_u16(high, 1)));
	*first4 = vandq_u32(packed, vdupq_n_u32(0x0000FFFFu));
	*last2 = vshrq_n_u32(packed, 16);
}

static inline uint32x4_t decode_four_medium(uint8x16_t shuffled) {
	uint32x4_t words = vreinterpretq_u32_u8(shuffled);
	uint32x4_t low = vandq_u32(words, vdupq_n_u32(0x0000007F));
	uint32x4_t mid = vandq_u32(words, vdupq_n_u32(0x00007F00));
	uint32x4_t high = vandq_u32(words, vdupq_n_u32(0x007F0000));
	return vorrq_u32(low, vorrq_u32(vshrq_n_u32(mid, 1), vshrq_n_u32(high, 2)));
}

static inline uint32x4_t decode_two_long(uint8x16_t input, uint8_t index) {
	uint8x16_t data = vandq_u8(input, vdupq_n_u8(0x7F));
	uint8x16_t shuffled = shuffle_bytes(data, index);
	uint16x8_t words = vreinterpretq_u16_u8(shuffled);
	static const uint16_t mul_lanes[8] = {128, 64, 32, 16, 128, 64, 32, 16};
	uint16x8_t split = vmulq_u16(words, vld1q_u16(mul_lanes));
	uint16x8_t shifted = vreinterpretq_u16_u64(
	    vshlq_n_u64(vreinterpretq_u64_u16(split), 8));
	uint16x8_t recombined = vorrq_u16(split, shifted);
	uint16x8_t low_byte = vreinterpretq_u16_u64(
	    vshrq_n_u64(vreinterpretq_u64_u8(shuffled), 56));
	uint8x16_t evens = vreinterpretq_u8_u16(vorrq_u16(recombined, low_byte));
	static const uint8_t pack_even[16] = {0, 2, 4, 6, 8, 10, 12, 14,
	                                      0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF};
	return vreinterpretq_u32_u8(vqtbl1q_u8(evens, vld1q_u8(pack_even)));
}

static const uint8_t kTwoByteShuffle[16] = {0, 1, 8,  9,  2,  3,  10, 11,
                                          4, 5, 0xFF, 0xFF, 6,  7,  0xFF, 0xFF};

static inline void decode_six_onebyte(uint8x16_t v, uint32_t *out) {
	uint16x8_t words = vmovl_u8(vget_low_u8(v));
	store_u32x4(out, vmovl_u16(vget_low_u16(words)));
	vst1_u32(out + 4, vget_low_u32(vmovl_u16(vget_high_u16(words))));
}

static inline void decode_six_twobyte(uint8x16_t v, uint32_t *out) {
	uint32x4_t first4, last2;
	decode_six_short(vqtbl1q_u8(v, vld1q_u8(kTwoByteShuffle)), &first4, &last2);
	store_u32x4(out, first4);
	vst1_u32(out + 4, vget_low_u32(last2));
}

static inline void apply_delta(uint32_t *out, int n, uint32_t *prev) {
	uint32_t running = *prev;
	for (int i = 0; i < n; ++i) {
		running += out[i];
		out[i] = running;
	}
	*prev = running;
}

static inline void decode_six_onebyte_delta(uint8x16_t v, uint32_t *out, uint32_t *prev) {
	decode_six_onebyte(v, out);
	apply_delta(out, 6, prev);
}

static inline void decode_six_twobyte_delta(uint8x16_t v, uint32_t *out, uint32_t *prev) {
	decode_six_twobyte(v, out);
	apply_delta(out, 6, prev);
}

/* Decode one masked group. Does not take the 16-int one-byte fast path. */
static uint64_t read_group_vec(const uint8_t *in, uint8x16_t initial, uint32_t *out,
                               uint32_t mask, uint64_t *ints_read) {
	index_bytes_consumed combined = combined_lookup[mask & 0xFFFu];
	uint64_t consumed = combined.bytes_consumed;
	uint8_t index = combined.index;

	if (index < 64) {
		uint32x4_t first4, last2;
		*ints_read = 6;
		decode_six_short(shuffle_bytes(initial, index), &first4, &last2);
		store_u32x4(out, first4);
		vst1_u32(out + 4, vget_low_u32(last2));
		return consumed;
	}
	if (index < 145) {
		*ints_read = 4;
		store_u32x4(out, decode_four_medium(shuffle_bytes(initial, index)));
		return consumed;
	}

	*ints_read = 2;
	(void)in;
	vst1_u32(out, vget_low_u32(decode_two_long(initial, index)));
	return consumed;
}

static uint64_t read_group_delta_vec(const uint8_t *in, uint8x16_t initial, uint32_t *out,
                                     uint32_t mask, uint64_t *ints_read, uint32_t *prev) {
	index_bytes_consumed combined = combined_lookup[mask & 0xFFFu];
	uint64_t consumed = combined.bytes_consumed;
	uint8_t index = combined.index;

	if (index < 64) {
		uint32x4_t first4, last2;
		*ints_read = 6;
		decode_six_short(shuffle_bytes(initial, index), &first4, &last2);
		first4 = prefix_sum4(first4, *prev);
		store_u32x4(out, first4);
		*prev = vgetq_lane_u32(first4, 3);
		last2 = prefix_sum2(last2, *prev);
		vst1_u32(out + 4, vget_low_u32(last2));
		*prev = vgetq_lane_u32(last2, 1);
		return consumed;
	}
	if (index < 145) {
		uint32x4_t decoded = prefix_sum4(decode_four_medium(shuffle_bytes(initial, index)), *prev);
		*ints_read = 4;
		store_u32x4(out, decoded);
		*prev = vgetq_lane_u32(decoded, 3);
		return consumed;
	}

	{
		uint32x4_t decoded = prefix_sum2(decode_two_long(initial, index), *prev);
		*ints_read = 2;
		(void)in;
		vst1_u32(out, vget_low_u32(decoded));
		*prev = vgetq_lane_u32(decoded, 1);
		return consumed;
	}
}

static uint64_t read_group_delta(const uint8_t *in, uint32_t *out, uint32_t mask,
                                 uint64_t *ints_read, uint32_t *prev) {
	return read_group_delta_vec(in, load16(in), out, mask, ints_read, prev);
}

size_t masked_vbyte_decode(const uint8_t *in, uint32_t *out, uint64_t length) {
	size_t consumed = 0;
	uint64_t count = 0;
	int irregular = 0;

	while (count + 16 <= length) {
		if (irregular) {
			return decode_scalar_range(in, out, count, length, consumed);
		}

		uint8x16_t v = load16(in + consumed);
		if (all_one_byte(v)) {
			decode_16_one_byte(v, out + count);
			consumed += 16;
			count += 16;
			while (count + 64 <= length) {
				uint8x16_t v0 = load16(in + consumed);
				uint8x16_t v1 = load16(in + consumed + 16);
				uint8x16_t v2 = load16(in + consumed + 32);
				uint8x16_t v3 = load16(in + consumed + 48);
				if (!all_one_byte(vorrq_u8(vorrq_u8(v0, v1), vorrq_u8(v2, v3)))) {
					break;
				}
				decode_16_one_byte(v0, out + count);
				decode_16_one_byte(v1, out + count + 16);
				decode_16_one_byte(v2, out + count + 32);
				decode_16_one_byte(v3, out + count + 48);
				consumed += 64;
				count += 64;
			}
			continue;
		}

		uint32_t mask = continuation_mask(v);
		uint32_t low = mask & 0xFFFu;
		if (low == 0) {
			do {
				decode_six_onebyte(v, out + count);
				consumed += 6;
				count += 6;
				if (count + 16 > length) {
					break;
				}
				v = load16(in + consumed);
				if (all_one_byte(v)) {
					break;
				}
				mask = continuation_mask(v);
			} while ((mask & 0xFFFu) == 0);
			continue;
		}
		if (low == 0x555u) {
			do {
				decode_six_twobyte(v, out + count);
				consumed += 12;
				count += 6;
				if (count + 16 > length) {
					break;
				}
				v = load16(in + consumed);
				if (all_one_byte(v)) {
					break;
				}
				mask = continuation_mask(v);
			} while ((mask & 0xFFFu) == 0x555u);
			continue;
		}

		index_bytes_consumed combined = combined_lookup[low];
		if (combined.bytes_consumed == 0) {
			break;
		}
		if (combined.index < 64) {
			do {
				uint32x4_t first4, last2;
				decode_six_short(shuffle_bytes(v, combined.index), &first4, &last2);
				store_u32x4(out + count, first4);
				vst1_u32(out + count + 4, vget_low_u32(last2));
				consumed += combined.bytes_consumed;
				count += 6;
				if (count + 16 > length) {
					break;
				}
				v = load16(in + consumed);
				if (all_one_byte(v)) {
					break;
				}
				mask = continuation_mask(v);
				low = mask & 0xFFFu;
				if (low == 0 || low == 0x555u) {
					break;
				}
				combined = combined_lookup[low];
			} while (combined.bytes_consumed != 0 && combined.index < 64);
			continue;
		}
		if (combined.index < 145) {
			do {
				store_u32x4(out + count, decode_four_medium(shuffle_bytes(v, combined.index)));
				consumed += combined.bytes_consumed;
				count += 4;
				if (count + 16 > length) {
					break;
				}
				v = load16(in + consumed);
				if (all_one_byte(v)) {
					break;
				}
				combined = combined_lookup[continuation_mask(v) & 0xFFFu];
			} while (combined.bytes_consumed != 0 && combined.index >= 64 &&
			         combined.index < 145);
			continue;
		}

		/* Four- and five-byte values use a shuffle index that changes on mixed
		 * streams. Stay on NEON only while that index repeats. */
		if (count + 18 <= length) {
			uint8x16_t next = load16(in + consumed + combined.bytes_consumed);
			if (!all_one_byte(next)) {
				index_bytes_consumed nxt = combined_lookup[continuation_mask(next) & 0xFFFu];
				if (nxt.bytes_consumed != 0 && nxt.index != combined.index) {
					irregular = 1;
					continue;
				}
			}
		}
		{
			uint8_t index = combined.index;
			do {
				vst1_u32(out + count, vget_low_u32(decode_two_long(v, combined.index)));
				consumed += combined.bytes_consumed;
				count += 2;
				if (count + 16 > length) {
					break;
				}
				v = load16(in + consumed);
				if (all_one_byte(v)) {
					break;
				}
				combined = combined_lookup[continuation_mask(v) & 0xFFFu];
			} while (combined.bytes_consumed != 0 && combined.index == index);
		}
	}

	return decode_scalar_range(in, out, count, length, consumed);
}

size_t masked_vbyte_decode_delta(const uint8_t *in, uint32_t *out, uint64_t length,
                                 uint32_t prev) {
	size_t consumed = 0;
	uint64_t count = 0;
	int irregular = 0;
	int resume_misses = 0;

	while (count + 16 <= length) {
		if (irregular == 2) {
			return decode_scalar_range_delta(in, out, count, length, consumed, prev);
		}
		if (irregular) {
			uint8x16_t probe = load16(in + consumed);
			int resume = all_one_byte(probe);
			if (!resume) {
				uint32_t probe_low = continuation_mask(probe) & 0xFFFu;
				resume = (probe_low == 0 || probe_low == 0x555u);
			}
			if (!resume) {
				resume_misses += 1;
				if (resume_misses >= 2) {
					return decode_scalar_range_delta(in, out, count, length, consumed, prev);
				}
				uint64_t limit = count + 8;
				if (limit > length) {
					limit = length;
				}
				while (count < limit) {
					consumed += (size_t)read_int_delta(in + consumed, out + count, &prev);
					count += 1;
				}
				continue;
			}
			irregular = 0;
			resume_misses = 0;
		}

		uint8x16_t v = load16(in + consumed);
		if (all_one_byte(v)) {
			uint32x4_t prevv = decode_16_one_byte_delta_vec(v, out + count, vdupq_n_u32(prev));
			consumed += 16;
			count += 16;
			while (count + 64 <= length) {
				uint8x16_t v0 = load16(in + consumed);
				uint8x16_t v1 = load16(in + consumed + 16);
				uint8x16_t v2 = load16(in + consumed + 32);
				uint8x16_t v3 = load16(in + consumed + 48);
				if (!all_one_byte(vorrq_u8(vorrq_u8(v0, v1), vorrq_u8(v2, v3)))) {
					break;
				}
				prevv = decode_16_one_byte_delta_vec(v0, out + count, prevv);
				prevv = decode_16_one_byte_delta_vec(v1, out + count + 16, prevv);
				prevv = decode_16_one_byte_delta_vec(v2, out + count + 32, prevv);
				prevv = decode_16_one_byte_delta_vec(v3, out + count + 48, prevv);
				consumed += 64;
				count += 64;
			}
			prev = vgetq_lane_u32(prevv, 3);
			continue;
		}

		uint32_t mask = continuation_mask(v);
		uint32_t low = mask & 0xFFFu;
		if (low == 0) {
			do {
				decode_six_onebyte_delta(v, out + count, &prev);
				consumed += 6;
				count += 6;
				if (count + 16 > length) {
					break;
				}
				v = load16(in + consumed);
				if (all_one_byte(v)) {
					break;
				}
				mask = continuation_mask(v);
			} while ((mask & 0xFFFu) == 0);
			continue;
		}
		if (low == 0x555u) {
			do {
				decode_six_twobyte_delta(v, out + count, &prev);
				consumed += 12;
				count += 6;
				if (count + 16 > length) {
					break;
				}
				v = load16(in + consumed);
				if (all_one_byte(v)) {
					break;
				}
				mask = continuation_mask(v);
			} while ((mask & 0xFFFu) == 0x555u);
			continue;
		}

		index_bytes_consumed combined = combined_lookup[low];
		if (combined.bytes_consumed == 0) {
			break;
		}

		/* Mixed 1- and 2-byte deltas change shuffle index constantly. Scalar
		 * decode is faster there; SIMD stays on stable medium/long runs. */
		if (combined.index < 64) {
			irregular = 1;
			continue;
		}
		if (combined.index >= 145 && count + 20 <= length) {
			uint8x16_t next = load16(in + consumed + combined.bytes_consumed);
			if (!all_one_byte(next)) {
				index_bytes_consumed nxt = combined_lookup[continuation_mask(next) & 0xFFFu];
				if (nxt.bytes_consumed != 0 && nxt.index != combined.index) {
					irregular = 2;
					continue;
				}
			}
		}
		if (combined.index < 145) {
			do {
				store_u32x4(out + count, decode_four_medium(shuffle_bytes(v, combined.index)));
				apply_delta(out + count, 4, &prev);
				consumed += combined.bytes_consumed;
				count += 4;
				if (count + 16 > length) {
					break;
				}
				v = load16(in + consumed);
				if (all_one_byte(v)) {
					break;
				}
				combined = combined_lookup[continuation_mask(v) & 0xFFFu];
			} while (combined.bytes_consumed != 0 && combined.index >= 64 &&
			         combined.index < 145);
			continue;
		}
		{
			uint8_t index = combined.index;
			do {
				vst1_u32(out + count, vget_low_u32(decode_two_long(v, combined.index)));
				apply_delta(out + count, 2, &prev);
				consumed += combined.bytes_consumed;
				count += 2;
				if (count + 16 > length) {
					break;
				}
				v = load16(in + consumed);
				if (all_one_byte(v)) {
					break;
				}
				combined = combined_lookup[continuation_mask(v) & 0xFFFu];
			} while (combined.bytes_consumed != 0 && combined.index == index);
		}
	}

	return decode_scalar_range_delta(in, out, count, length, consumed, prev);
}

size_t masked_vbyte_decode_fromcompressedsize(const uint8_t *in, uint32_t *out,
                                              size_t inputsize) {
	size_t consumed = 0;
	uint32_t *initout = out;

	while (consumed + 16 <= inputsize) {
		uint8x16_t v = load16(in + consumed);
		if (all_one_byte(v)) {
			decode_16_one_byte(v, out);
			consumed += 16;
			out += 16;
			continue;
		}
		uint32_t low = continuation_mask(v) & 0xFFFu;
		if (low == 0) {
			decode_six_onebyte(v, out);
			consumed += 6;
			out += 6;
			continue;
		}
		if (low == 0x555u) {
			decode_six_twobyte(v, out);
			consumed += 12;
			out += 6;
			continue;
		}
		uint64_t ints_read = 0;
		uint64_t bytes = read_group_vec(in + consumed, v, out, low, &ints_read);
		if (bytes == 0 || consumed + bytes > inputsize) {
			break;
		}
		consumed += (size_t)bytes;
		out += ints_read;
	}

	while (consumed < inputsize) {
		unsigned int shift = 0;
		for (uint32_t v = 0; consumed < inputsize; shift += 7) {
			uint8_t c = in[consumed++];
			if ((c & 128) == 0) {
				out[0] = v + ((uint32_t)c << shift);
				++out;
				break;
			}
			v += (uint32_t)(c & 127) << shift;
		}
	}
	return (size_t)(out - initout);
}

size_t masked_vbyte_decode_fromcompressedsize_delta(const uint8_t *in, uint32_t *out,
                                                    size_t inputsize, uint32_t prev) {
	size_t consumed = 0;
	uint32_t *initout = out;

	while (consumed + 16 <= inputsize) {
		uint8x16_t v = load16(in + consumed);
		if (all_one_byte(v)) {
			decode_16_one_byte_delta(v, out, &prev);
			consumed += 16;
			out += 16;
			continue;
		}
		uint32_t mask = continuation_mask(v);
		uint32_t low = mask & 0xFFFu;
		if (low == 0) {
			decode_six_onebyte_delta(v, out, &prev);
			consumed += 6;
			out += 6;
			continue;
		}
		if (low == 0x555u) {
			decode_six_twobyte_delta(v, out, &prev);
			consumed += 12;
			out += 6;
			continue;
		}
		uint64_t ints_read = 0;
		uint64_t bytes = read_group_delta_vec(in + consumed, v, out, mask, &ints_read, &prev);
		if (bytes == 0 || consumed + bytes > inputsize) {
			break;
		}
		consumed += (size_t)bytes;
		out += ints_read;
	}

	while (consumed < inputsize) {
		unsigned int shift = 0;
		for (uint32_t v = 0; consumed < inputsize; shift += 7) {
			uint8_t c = in[consumed++];
			if ((c & 128) == 0) {
				prev += v + ((uint32_t)c << shift);
				out[0] = prev;
				++out;
				break;
			}
			v += (uint32_t)(c & 127) << shift;
		}
	}
	return (size_t)(out - initout);
}

static int first_ge_u32x4(uint32x4_t vals, int n, uint32_t key, uint32_t *presult) {
	uint32_t tmp[4];
	store_u32x4(tmp, vals);
	for (int i = 0; i < n; ++i) {
		if (tmp[i] >= key) {
			*presult = tmp[i];
			return i;
		}
	}
	return -1;
}

int masked_vbyte_search_delta(const uint8_t *in, uint64_t length, uint32_t prev,
                              uint32_t key, uint32_t *presult) {
	size_t consumed = 0;
	uint64_t count = 0;

	while (count + 16 <= length) {
		uint8x16_t v = load16(in + consumed);
		if (all_one_byte(v)) {
			uint16x8_t lo = vmovl_u8(vget_low_u8(v));
			uint16x8_t hi = vmovl_u8(vget_high_u8(v));
			uint32x4_t blocks[4] = {
			    prefix_sum4(vmovl_u16(vget_low_u16(lo)), prev),
			    vdupq_n_u32(0), vdupq_n_u32(0), vdupq_n_u32(0)};
			prev = vgetq_lane_u32(blocks[0], 3);
			blocks[1] = prefix_sum4(vmovl_u16(vget_high_u16(lo)), prev);
			prev = vgetq_lane_u32(blocks[1], 3);
			blocks[2] = prefix_sum4(vmovl_u16(vget_low_u16(hi)), prev);
			prev = vgetq_lane_u32(blocks[2], 3);
			blocks[3] = prefix_sum4(vmovl_u16(vget_high_u16(hi)), prev);
			prev = vgetq_lane_u32(blocks[3], 3);
			for (int b = 0; b < 4; ++b) {
				int off = first_ge_u32x4(blocks[b], 4, key, presult);
				if (off >= 0) {
					return (int)(count + (uint64_t)(b * 4 + off));
				}
			}
			consumed += 16;
			count += 16;
			continue;
		}

		uint32_t mask = continuation_mask(v);
		index_bytes_consumed combined = combined_lookup[mask & 0xFFFu];
		uint8_t index = combined.index;
		uint64_t bytes = combined.bytes_consumed;
		if (index < 64) {
			uint32x4_t first4, last2;
			decode_six_short(shuffle_bytes(v, index), &first4, &last2);
			first4 = prefix_sum4(first4, prev);
			prev = vgetq_lane_u32(first4, 3);
			last2 = prefix_sum2(last2, prev);
			prev = vgetq_lane_u32(last2, 1);
			int off = first_ge_u32x4(first4, 4, key, presult);
			if (off >= 0) {
				return (int)(count + (uint64_t)off);
			}
			off = first_ge_u32x4(last2, 2, key, presult);
			if (off >= 0) {
				return (int)(count + 4 + (uint64_t)off);
			}
			consumed += (size_t)bytes;
			count += 6;
			continue;
		}
		if (index < 145) {
			uint32x4_t decoded = prefix_sum4(decode_four_medium(shuffle_bytes(v, index)), prev);
			prev = vgetq_lane_u32(decoded, 3);
			int off = first_ge_u32x4(decoded, 4, key, presult);
			if (off >= 0) {
				return (int)(count + (uint64_t)off);
			}
			consumed += (size_t)bytes;
			count += 4;
			continue;
		}
		{
			uint32x4_t decoded = prefix_sum2(decode_two_long(v, index), prev);
			prev = vgetq_lane_u32(decoded, 1);
			int off = first_ge_u32x4(decoded, 2, key, presult);
			if (off >= 0) {
				return (int)(count + (uint64_t)off);
			}
			consumed += (size_t)bytes;
			count += 2;
		}
	}

	for (; count < length; ++count) {
		uint32_t out;
		consumed += (size_t)read_int_delta(in + consumed, &out, &prev);
		if (key <= prev) {
			*presult = prev;
			return (int)count;
		}
	}
	*presult = key + 1;
	return (int)length;
}

uint32_t masked_vbyte_select_delta(const uint8_t *in, uint64_t length,
                                   uint32_t prev, size_t slot) {
	size_t consumed = 0;
	uint64_t count = 0;

	while (count < slot + 1) {
		if (count + 16 <= length) {
			uint8x16_t v = load16(in + consumed);
			if (all_one_byte(v)) {
				uint32_t tmp[16];
				decode_16_one_byte_delta(v, tmp, &prev);
				if (slot < count + 16) {
					return tmp[slot - count];
				}
				consumed += 16;
				count += 16;
				continue;
			}
			uint32_t tmp[6];
			uint64_t ints_read = 0;
			uint64_t bytes = read_group_delta(in + consumed, tmp, continuation_mask(v),
			                                  &ints_read, &prev);
			if (slot < count + ints_read) {
				return tmp[slot - count];
			}
			consumed += (size_t)bytes;
			count += ints_read;
			continue;
		}
		uint32_t out;
		consumed += (size_t)read_int_delta(in + consumed, &out, &prev);
		++count;
	}
	return prev;
}
