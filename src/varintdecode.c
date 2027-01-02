#include "varintdecode.h"

#if defined(_MSC_VER)
#define ALIGNED(x) __declspec(align(x))
#else
#if defined(__GNUC__)
#define ALIGNED(x) __attribute__ ((aligned(x)))
#endif
#endif


#if defined(_MSC_VER)
# include <intrin.h>
/* 64-bit needs extending */
# define SIMDCOMP_CTZ(result, mask) do { \
        unsigned long index; \
        if (!_BitScanForward(&(index), (mask))) { \
            (result) = 32U; \
        } else { \
            (result) = (uint32_t)(index); \
        } \
    } while (0)
#else
#include <x86intrin.h>
# define SIMDCOMP_CTZ(result, mask) \
    result = __builtin_ctz(mask)
#endif

#include "varintdecode_tables.h"


static const __m128i* vectors = (const __m128i*)vectorsrawbytes;

static int read_int(const uint8_t* in, uint32_t* out) {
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

static inline int read_int_delta(const uint8_t* in, uint32_t* out, uint32_t* prev) {
	*out = in[0] & 0x7F;
	if (in[0] < 128) {
		*prev += *out;
		*out = *prev;
		return 1;
	}
	*out = ((in[1] & 0x7FU) << 7) | *out;
	if (in[1] < 128) {
		*prev += *out;
		*out = *prev;
		return 2;
	}
	*out = ((in[2] & 0x7FU) << 14) | *out;
	if (in[2] < 128) {
		*prev += *out;
		*out = *prev;
		return 3;
	}
	*out = ((in[3] & 0x7FU) << 21) | *out;
	if (in[3] < 128) {
		*prev += *out;
		*out = *prev;
		return 4;
	}
	*out = ((in[4] & 0x7FU) << 28) | *out;
	*prev += *out;
	*out = *prev;
	return 5;
}


static uint64_t masked_vbyte_read_group(const uint8_t* in, uint32_t* out,
		uint64_t mask, uint64_t* ints_read) {
	__m128i initial = _mm_lddqu_si128((const __m128i *) (in));
	__m128i * mout = (__m128i *) out;

	if (!(mask & 0xFFFF)) {
		__m128i result = _mm_cvtepi8_epi32(initial);
		_mm_storeu_si128(mout, result);
		initial = _mm_srli_si128(initial, 4);
		result = _mm_cvtepi8_epi32(initial);
		_mm_storeu_si128(mout + 1, result);
		initial = _mm_srli_si128(initial, 4);
		result = _mm_cvtepi8_epi32(initial);
		_mm_storeu_si128(mout + 2, result);
		initial = _mm_srli_si128(initial, 4);
		result = _mm_cvtepi8_epi32(initial);
		_mm_storeu_si128(mout + 3, result);
		*ints_read = 16;
		return 16;
	}

	uint32_t low_12_bits = mask & 0xFFF;
	// combine index and bytes consumed into a single lookup
	index_bytes_consumed combined = combined_lookup[low_12_bits];
	uint64_t consumed = combined.bytes_consumed;
	uint8_t index = combined.index;

	__m128i shuffle_vector = vectors[index];

	if (index < 64) {
		*ints_read = 6;
		__m128i bytes_to_decode = _mm_shuffle_epi8(initial, shuffle_vector);
		__m128i low_bytes = _mm_and_si128(bytes_to_decode,
				_mm_set1_epi16(0x007F));
		__m128i high_bytes = _mm_and_si128(bytes_to_decode,
				_mm_set1_epi16(0x7F00));
		__m128i high_bytes_shifted = _mm_srli_epi16(high_bytes, 1);
		__m128i packed_result = _mm_or_si128(low_bytes, high_bytes_shifted);
		__m128i unpacked_result_a = _mm_and_si128(packed_result,
				_mm_set1_epi32(0x0000FFFF));
		_mm_storeu_si128(mout, unpacked_result_a);
		__m128i unpacked_result_b = _mm_srli_epi32(packed_result, 16);
		_mm_storel_epi64(mout+1, unpacked_result_b);
		//_mm_storeu_si128(mout + 1, unpacked_result_b); // maybe faster to write 16 bytes?
		return consumed;
	}
	if (index < 145) {

		*ints_read = 4;

		__m128i bytes_to_decode = _mm_shuffle_epi8(initial, shuffle_vector);
		__m128i low_bytes = _mm_and_si128(bytes_to_decode,
				_mm_set1_epi32(0x0000007F));
		__m128i middle_bytes = _mm_and_si128(bytes_to_decode,
				_mm_set1_epi32(0x00007F00));
		__m128i high_bytes = _mm_and_si128(bytes_to_decode,
				_mm_set1_epi32(0x007F0000));
		__m128i middle_bytes_shifted = _mm_srli_epi32(middle_bytes, 1);
		__m128i high_bytes_shifted = _mm_srli_epi32(high_bytes, 2);
		__m128i low_middle = _mm_or_si128(low_bytes, middle_bytes_shifted);
		__m128i result = _mm_or_si128(low_middle, high_bytes_shifted);
		_mm_storeu_si128(mout, result);
		return consumed;
	}

	*ints_read = 2;

	__m128i data_bits = _mm_and_si128(initial, _mm_set1_epi8(0x7F));
	__m128i bytes_to_decode = _mm_shuffle_epi8(data_bits, shuffle_vector);
	__m128i split_bytes = _mm_mullo_epi16(bytes_to_decode,
			_mm_setr_epi16(128, 64, 32, 16, 128, 64, 32, 16));
	__m128i shifted_split_bytes = _mm_slli_epi64(split_bytes, 8);
	__m128i recombined = _mm_or_si128(split_bytes, shifted_split_bytes);
	__m128i low_byte = _mm_srli_epi64(bytes_to_decode, 56);
	__m128i result_evens = _mm_or_si128(recombined, low_byte);
	__m128i result = _mm_shuffle_epi8(result_evens,
			_mm_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, -1, -1, -1, -1, -1, -1, -1,
					-1));
	_mm_storel_epi64(mout, result);
	//_mm_storeu_si128(mout, result);  // maybe faster to write 16 bytes?

	return consumed;
}

static inline __m128i PrefixSum(__m128i curr, __m128i prev) {
	__m128i Add = _mm_slli_si128(curr, 4);  // Cycle 1: [- A B C] (already done)
	prev = _mm_shuffle_epi32(prev, 0xff); // Cycle 2: [P P P P]
	curr = _mm_add_epi32(curr, Add);                    // Cycle 2: [A AB BC CD]
	Add = _mm_slli_si128(curr, 8);                     // Cycle 3: [- - A AB]
	curr = _mm_add_epi32(curr, prev);               // Cycle 3: [PA PAB PBC PCD]
	curr = _mm_add_epi32(curr, Add);             // Cycle 4: [PA PAB PABC PABCD]
	return curr;
}

// only the first two ints of curr are meaningful, rest is garbage to beignored
static inline __m128i PrefixSum2ints(__m128i curr, __m128i prev) {
	__m128i Add = _mm_slli_si128(curr, 4);  // Cycle 1: [- A B G] (already done)
	prev = _mm_shuffle_epi32(prev, 0xff);                // Cycle 2: [P P P P]
	curr = _mm_add_epi32(curr, Add);                    // Cycle 2: [A AB BG GG]
	curr = _mm_shuffle_epi32(curr, 0x54);                //Cycle 3:[A AB AB AB]
	curr = _mm_add_epi32(curr, prev);               // Cycle 4: [PA PAB PAB PAB]
	return curr;
}

static uint64_t masked_vbyte_read_group_delta(const uint8_t* in, uint32_t* out,
		uint64_t mask, uint64_t* ints_read, __m128i * prev) {
	__m128i initial = _mm_lddqu_si128((const __m128i *) (in));
	__m128i * mout = (__m128i *) out;

	if (!(mask & 0xFFFF)) {
		__m128i result = _mm_cvtepi8_epi32(initial);
		*prev = PrefixSum(result, *prev);
		_mm_storeu_si128(mout, *prev);
		initial = _mm_srli_si128(initial, 4);
		result = _mm_cvtepi8_epi32(initial);
		*prev = PrefixSum(result, *prev);
		_mm_storeu_si128(mout + 1, *prev);
		initial = _mm_srli_si128(initial, 4);
		result = _mm_cvtepi8_epi32(initial);
		*prev = PrefixSum(result, *prev);
		_mm_storeu_si128(mout + 2, *prev);
		initial = _mm_srli_si128(initial, 4);
		result = _mm_cvtepi8_epi32(initial);
		*prev = PrefixSum(result, *prev);
		_mm_storeu_si128(mout + 3, *prev);
		*ints_read = 16;
		return 16;
	}

	uint32_t low_12_bits = mask & 0xFFF;
	// combine index and bytes consumed into a single lookup
	index_bytes_consumed combined = combined_lookup[low_12_bits];
	uint64_t consumed = combined.bytes_consumed;
	uint8_t index = combined.index;

	__m128i shuffle_vector = vectors[index];

	if (index < 64) {
		*ints_read = 6;
		__m128i bytes_to_decode = _mm_shuffle_epi8(initial, shuffle_vector);
		__m128i low_bytes = _mm_and_si128(bytes_to_decode,
				_mm_set1_epi16(0x007F));
		__m128i high_bytes = _mm_and_si128(bytes_to_decode,
				_mm_set1_epi16(0x7F00));
		__m128i high_bytes_shifted = _mm_srli_epi16(high_bytes, 1);
		__m128i packed_result = _mm_or_si128(low_bytes, high_bytes_shifted);
		__m128i unpacked_result_a = _mm_and_si128(packed_result,
				_mm_set1_epi32(0x0000FFFF));
		*prev = PrefixSum(unpacked_result_a, *prev);
		_mm_storeu_si128(mout, *prev);
		__m128i unpacked_result_b = _mm_srli_epi32(packed_result, 16);
		*prev = PrefixSum2ints(unpacked_result_b, *prev);
        _mm_storel_epi64(mout + 1, *prev);
		return consumed;
	}
	if (index < 145) {

		*ints_read = 4;

		__m128i bytes_to_decode = _mm_shuffle_epi8(initial, shuffle_vector);
		__m128i low_bytes = _mm_and_si128(bytes_to_decode,
				_mm_set1_epi32(0x0000007F));
		__m128i middle_bytes = _mm_and_si128(bytes_to_decode,
				_mm_set1_epi32(0x00007F00));
		__m128i high_bytes = _mm_and_si128(bytes_to_decode,
				_mm_set1_epi32(0x007F0000));
		__m128i middle_bytes_shifted = _mm_srli_epi32(middle_bytes, 1);
		__m128i high_bytes_shifted = _mm_srli_epi32(high_bytes, 2);
		__m128i low_middle = _mm_or_si128(low_bytes, middle_bytes_shifted);
		__m128i result = _mm_or_si128(low_middle, high_bytes_shifted);
		*prev = PrefixSum(result, *prev);
		_mm_storeu_si128(mout, *prev);
		return consumed;
	}

	*ints_read = 2;

	__m128i data_bits = _mm_and_si128(initial, _mm_set1_epi8(0x7F));
	__m128i bytes_to_decode = _mm_shuffle_epi8(data_bits, shuffle_vector);
	__m128i split_bytes = _mm_mullo_epi16(bytes_to_decode,
			_mm_setr_epi16(128, 64, 32, 16, 128, 64, 32, 16));
	__m128i shifted_split_bytes = _mm_slli_epi64(split_bytes, 8);
	__m128i recombined = _mm_or_si128(split_bytes, shifted_split_bytes);
	__m128i low_byte = _mm_srli_epi64(bytes_to_decode, 56);
	__m128i result_evens = _mm_or_si128(recombined, low_byte);
	__m128i result = _mm_shuffle_epi8(result_evens,
			_mm_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, -1, -1, -1, -1, -1, -1, -1,
					-1));
	*prev = PrefixSum2ints(result, *prev);
    _mm_storel_epi64(mout, *prev);
	return consumed;
}


static int read_int_group(const uint8_t* in, uint32_t* out, int* ints_read) {

	__m128i initial = _mm_lddqu_si128((const __m128i *) in);
	__m128i * const mout = (__m128i *) out;

	int mask = _mm_movemask_epi8(initial);
	if (mask == 0) {
		__m128i result;
		result = _mm_cvtepi8_epi32(initial);
		initial = _mm_srli_si128(initial, 4);
		_mm_storeu_si128(mout, result);
		result = _mm_cvtepi8_epi32(initial);
		initial = _mm_srli_si128(initial, 4);
		_mm_storeu_si128(mout + 1, result);
		result = _mm_cvtepi8_epi32(initial);
		initial = _mm_srli_si128(initial, 4);
		_mm_storeu_si128(mout + 2, result);
		result = _mm_cvtepi8_epi32(initial);
		_mm_storeu_si128(mout + 3, result);
		*ints_read = 16;
		return 16;
	}
	int mask2 = mask & 0xFFF;
	index_bytes_consumed combined = combined_lookup[mask2];

	int index = combined.index;

	__m128i shuffle_vector = vectors[index];
	int consumed = combined.bytes_consumed;

	if (index < 64) {
		*ints_read = 6;
		__m128i bytes_to_decode = _mm_shuffle_epi8(initial, shuffle_vector);
		__m128i low_bytes = _mm_and_si128(bytes_to_decode,
				_mm_set1_epi16(0x007F));
		__m128i high_bytes = _mm_and_si128(bytes_to_decode,
				_mm_set1_epi16(0x7F00));
		__m128i high_bytes_shifted = _mm_srli_epi16(high_bytes, 1);
		__m128i packed_result = _mm_or_si128(low_bytes, high_bytes_shifted);
		__m128i unpacked_result_a = _mm_and_si128(packed_result,
				_mm_set1_epi32(0x0000FFFF));
		_mm_storeu_si128(mout, unpacked_result_a);
		__m128i unpacked_result_b = _mm_srli_epi32(packed_result, 16);
		_mm_storel_epi64(mout + 1, unpacked_result_b);
		return consumed;
	}
	if (index < 145) {

		*ints_read = 4;

		__m128i bytes_to_decode = _mm_shuffle_epi8(initial, shuffle_vector);
		__m128i low_bytes = _mm_and_si128(bytes_to_decode,
				_mm_set1_epi32(0x0000007F));
		__m128i middle_bytes = _mm_and_si128(bytes_to_decode,
				_mm_set1_epi32(0x00007F00));
		__m128i high_bytes = _mm_and_si128(bytes_to_decode,
				_mm_set1_epi32(0x007F0000));
		__m128i middle_bytes_shifted = _mm_srli_epi32(middle_bytes, 1);
		__m128i high_bytes_shifted = _mm_srli_epi32(high_bytes, 2);
		__m128i low_middle = _mm_or_si128(low_bytes, middle_bytes_shifted);
		__m128i result = _mm_or_si128(low_middle, high_bytes_shifted);
		_mm_storeu_si128(mout, result);
		return consumed;
	}

	*ints_read = 2;

	__m128i data_bits = _mm_and_si128(initial, _mm_set1_epi8(0x7F));
	__m128i bytes_to_decode = _mm_shuffle_epi8(data_bits, shuffle_vector);
	__m128i split_bytes = _mm_mullo_epi16(bytes_to_decode,
			_mm_setr_epi16(128, 64, 32, 16, 128, 64, 32, 16));
	__m128i shifted_split_bytes = _mm_slli_epi64(split_bytes, 8);
	__m128i recombined = _mm_or_si128(split_bytes, shifted_split_bytes);
	__m128i low_byte = _mm_srli_epi64(bytes_to_decode, 56);
	__m128i result_evens = _mm_or_si128(recombined, low_byte);
	__m128i result = _mm_shuffle_epi8(result_evens,
			_mm_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, -1, -1, -1, -1, -1, -1, -1,
					-1));

	_mm_storel_epi64(mout, result);
	return consumed;
}


// len_signed : number of ints we want to decode
size_t masked_vbyte_decode(const uint8_t* in, uint32_t* out,
		uint64_t length) {
	size_t consumed = 0; // number of bytes read
	uint64_t count = 0; // how many integers we have read so far

	uint64_t sig = 0;
	int availablebytes = 0;
	if (96 < length) {
		size_t scanned = 0;


#ifdef __AVX2__
		__m256i low = _mm256_loadu_si256((__m256i *)(in + scanned));
		uint32_t lowSig = _mm256_movemask_epi8(low);
#else
		__m128i low1 = _mm_loadu_si128((__m128i *) (in + scanned));
		uint32_t lowSig1 = _mm_movemask_epi8(low1);
		__m128i low2 = _mm_loadu_si128((__m128i *) (in + scanned + 16));
		uint32_t lowSig2 = _mm_movemask_epi8(low2);
		uint32_t lowSig = lowSig2 << 16;
		lowSig |= lowSig1;
#endif

		// excess verbosity to avoid problems with sign extension on conversions
		// better to think about what's happening and make it clearer
		__m128i high = _mm_loadu_si128((__m128i *) (in + scanned + 32));
		uint32_t highSig = _mm_movemask_epi8(high);
		uint64_t nextSig = highSig;
		nextSig <<= 32;
		nextSig |= lowSig;
		scanned += 48;

		do {
                        uint64_t thisSig = nextSig;

#ifdef __AVX2__
			low = _mm256_loadu_si256((__m256i *)(in + scanned));
			lowSig = _mm256_movemask_epi8(low);
#else
			low1 = _mm_loadu_si128((__m128i *) (in + scanned));
			lowSig1 = _mm_movemask_epi8(low1);
			low2 = _mm_loadu_si128((__m128i *) (in + scanned + 16));
			lowSig2 = _mm_movemask_epi8(low2);
			lowSig = lowSig2 << 16;
			lowSig |= lowSig1;
#endif

			high = _mm_loadu_si128((__m128i *) (in + scanned + 32));
			highSig = _mm_movemask_epi8(high);
			nextSig = highSig;
			nextSig <<= 32;
			nextSig |= lowSig;

			uint64_t remaining = scanned - (consumed + 48);
			sig = (thisSig << remaining) | sig;

			uint64_t reload = scanned - 16;
			scanned += 48;

			// need to reload when less than 16 scanned bytes remain in sig
			while (consumed < reload) {
				uint64_t ints_read;
				uint64_t bytes = masked_vbyte_read_group(in + consumed,
						out + count, sig, &ints_read);
				sig >>= bytes;

				// seems like this might force the compiler to prioritize shifting sig >>= bytes
				if (sig == 0xFFFFFFFFFFFFFFFF)
					return 0; // fake check to force earliest evaluation

				consumed += bytes;
				count += ints_read;
			}
		} while (count + 112 < length);  // 112 == 48 + 48 ahead for scanning + up to 16 remaining in sig
                sig = (nextSig << (scanned - consumed - 48)) | sig;
		availablebytes = scanned - consumed;
	}
	while (availablebytes + count < length) {
		if (availablebytes < 16) {
			if (availablebytes + count + 31 < length) {
#ifdef __AVX2__
				uint64_t newsigavx = (uint32_t) _mm256_movemask_epi8(_mm256_loadu_si256((__m256i *)(in + availablebytes + consumed)));
				sig |= (newsigavx << availablebytes);
#else
				uint64_t newsig = _mm_movemask_epi8(
						_mm_lddqu_si128(
								(const __m128i *) (in + availablebytes
										+ consumed)));
				uint64_t newsig2 = _mm_movemask_epi8(
						_mm_lddqu_si128(
								(const __m128i *) (in + availablebytes + 16
										+ consumed)));
				sig |= (newsig << availablebytes)
						| (newsig2 << (availablebytes + 16));
#endif
				availablebytes += 32;
			} else if (availablebytes + count + 15 < length) {
				int newsig = _mm_movemask_epi8(
						_mm_lddqu_si128(
								(const __m128i *) (in + availablebytes
										+ consumed)));
				sig |= newsig << availablebytes;
				availablebytes += 16;
			} else {
				break;
			}
		}
		uint64_t ints_read;

		uint64_t eaten = masked_vbyte_read_group(in + consumed, out + count,
				sig, &ints_read);
		consumed += eaten;
		availablebytes -= eaten;
		sig >>= eaten;
		count += ints_read;
	}
	for (; count < length; count++) {
		consumed += read_int(in + consumed, out + count);
	}
	return consumed;
}


// inputsize : number of input bytes we want to decode
// returns the number of written ints
size_t masked_vbyte_decode_fromcompressedsize(const uint8_t* in, uint32_t* out,
		size_t inputsize) {
	size_t consumed = 0; // number of bytes read
	uint32_t * initout = out;

	uint64_t sig = 0;
	int availablebytes = 0;
	if (96 < inputsize) {
		size_t scanned = 0;


#ifdef __AVX2__
		__m256i low = _mm256_loadu_si256((__m256i *)(in + scanned));
		uint32_t lowSig = _mm256_movemask_epi8(low);
#else
		__m128i low1 = _mm_loadu_si128((__m128i *) (in + scanned));
		uint32_t lowSig1 = _mm_movemask_epi8(low1);
		__m128i low2 = _mm_loadu_si128((__m128i *) (in + scanned + 16));
		uint32_t lowSig2 = _mm_movemask_epi8(low2);
		uint32_t lowSig = lowSig2 << 16;
		lowSig |= lowSig1;
#endif

		// excess verbosity to avoid problems with sign extension on conversions
		// better to think about what's happening and make it clearer
		__m128i high = _mm_loadu_si128((__m128i *) (in + scanned + 32));
		uint32_t highSig = _mm_movemask_epi8(high);
		uint64_t nextSig = highSig;
		nextSig <<= 32;
		nextSig |= lowSig;
		scanned += 48;

		do {
			uint64_t thisSig = nextSig;

#ifdef __AVX2__
			low = _mm256_loadu_si256((__m256i *)(in + scanned));
			lowSig = _mm256_movemask_epi8(low);
#else
			low1 = _mm_loadu_si128((__m128i *) (in + scanned));
			lowSig1 = _mm_movemask_epi8(low1);
			low2 = _mm_loadu_si128((__m128i *) (in + scanned + 16));
			lowSig2 = _mm_movemask_epi8(low2);
			lowSig = lowSig2 << 16;
			lowSig |= lowSig1;
#endif

			high = _mm_loadu_si128((__m128i *) (in + scanned + 32));
			highSig = _mm_movemask_epi8(high);
			nextSig = highSig;
			nextSig <<= 32;
			nextSig |= lowSig;

			uint64_t remaining = scanned - (consumed + 48);
			sig = (thisSig << remaining) | sig;

			uint64_t reload = scanned - 16;
			scanned += 48;

			// need to reload when less than 16 scanned bytes remain in sig
			while (consumed < reload) {
				uint64_t ints_read;
				uint64_t bytes = masked_vbyte_read_group(in + consumed,
						out, sig, &ints_read);
				sig >>= bytes;

				// seems like this might force the compiler to prioritize shifting sig >>= bytes
				if (sig == 0xFFFFFFFFFFFFFFFF)
					return 0; // fake check to force earliest evaluation

				consumed += bytes;
				out += ints_read;
			}
		} while (scanned + 112 < inputsize);  // 112 == 48 + 48 ahead for scanning + up to 16 remaining in sig
		sig = (nextSig << (scanned - consumed - 48)) | sig;
		availablebytes = scanned - consumed;
	}
	while (1) {
		if (availablebytes < 16) {
			if (availablebytes + consumed + 31 < inputsize) {
#ifdef __AVX2__
				uint64_t newsigavx = (uint32_t) _mm256_movemask_epi8(_mm256_loadu_si256((__m256i *)(in + availablebytes + consumed)));
				sig |= (newsigavx << availablebytes);
#else
				uint64_t newsig = _mm_movemask_epi8(
						_mm_lddqu_si128(
								(const __m128i *) (in + availablebytes
										+ consumed)));
				uint64_t newsig2 = _mm_movemask_epi8(
						_mm_lddqu_si128(
								(const __m128i *) (in + availablebytes + 16
										+ consumed)));
				sig |= (newsig << availablebytes)
						| (newsig2 << (availablebytes + 16));
#endif
				availablebytes += 32;
			} else if(availablebytes + consumed + 15 < inputsize ) {
				int newsig = _mm_movemask_epi8(
						_mm_lddqu_si128(
								(const __m128i *) (in + availablebytes
										+ consumed)));
				sig |= newsig << availablebytes;
				availablebytes += 16;
			} else {
				break;
			}
		}
		uint64_t ints_read;
		uint64_t bytes = masked_vbyte_read_group(in + consumed, out,
				sig, &ints_read);
		consumed += bytes;
		availablebytes -= bytes;
		sig >>= bytes;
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
			} else {
				v += (uint32_t)(c & 127) << shift;
			}
		}
	}
	return out - initout;
}


size_t read_ints(const uint8_t* in, uint32_t* out, int length) {
	size_t consumed = 0;
	int count;
	for (count = 0; count + 15 < length;) {
		int ints_read;
		consumed += read_int_group(in + consumed, out + count, &ints_read);
		count += ints_read;
	}
	for (; count < length; count++) {
		consumed += read_int(in + consumed, out + count);
	}
	return consumed;
}

static int read_int_group_delta(const uint8_t* in, uint32_t* out,
		int* ints_read, __m128i * prev) {

	__m128i initial = _mm_lddqu_si128((const __m128i *) in);
	__m128i * const mout = (__m128i *) out;

	int mask = _mm_movemask_epi8(initial);
	if (mask == 0) {
		__m128i result;
		result = _mm_cvtepi8_epi32(initial);
		initial = _mm_srli_si128(initial, 4);
		*prev = PrefixSum(result, *prev);
		_mm_storeu_si128(mout, *prev);
		result = _mm_cvtepi8_epi32(initial);
		initial = _mm_srli_si128(initial, 4);
		*prev = PrefixSum(result, *prev);
		_mm_storeu_si128(mout + 1, *prev);
		result = _mm_cvtepi8_epi32(initial);
		initial = _mm_srli_si128(initial, 4);
		*prev = PrefixSum(result, *prev);
		_mm_storeu_si128(mout + 2, *prev);
		result = _mm_cvtepi8_epi32(initial);
		*prev = PrefixSum(result, *prev);
		_mm_storeu_si128(mout + 3, *prev);
		*ints_read = 16;
		return 16;
	}
	int mask2 = mask & 0xFFF;
	index_bytes_consumed combined = combined_lookup[mask2];

	int index = combined.index;

	__m128i shuffle_vector = vectors[index];
	int consumed = combined.bytes_consumed;

	if (index < 64) {
		*ints_read = 6;
		__m128i bytes_to_decode = _mm_shuffle_epi8(initial, shuffle_vector);
		__m128i low_bytes = _mm_and_si128(bytes_to_decode,
				_mm_set1_epi16(0x007F));
		__m128i high_bytes = _mm_and_si128(bytes_to_decode,
				_mm_set1_epi16(0x7F00));
		__m128i high_bytes_shifted = _mm_srli_epi16(high_bytes, 1);
		__m128i packed_result = _mm_or_si128(low_bytes, high_bytes_shifted);
		__m128i unpacked_result_a = _mm_and_si128(packed_result,
				_mm_set1_epi32(0x0000FFFF));
		*prev = PrefixSum(unpacked_result_a, *prev);
		_mm_storeu_si128(mout, *prev);
		__m128i unpacked_result_b = _mm_srli_epi32(packed_result, 16);
		*prev = PrefixSum2ints(unpacked_result_b, *prev);
		_mm_storeu_si128(mout + 1, *prev);
		return consumed;
	}
	if (index < 145) {

		*ints_read = 4;

		__m128i bytes_to_decode = _mm_shuffle_epi8(initial, shuffle_vector);
		__m128i low_bytes = _mm_and_si128(bytes_to_decode,
				_mm_set1_epi32(0x0000007F));
		__m128i middle_bytes = _mm_and_si128(bytes_to_decode,
				_mm_set1_epi32(0x00007F00));
		__m128i high_bytes = _mm_and_si128(bytes_to_decode,
				_mm_set1_epi32(0x007F0000));
		__m128i middle_bytes_shifted = _mm_srli_epi32(middle_bytes, 1);
		__m128i high_bytes_shifted = _mm_srli_epi32(high_bytes, 2);
		__m128i low_middle = _mm_or_si128(low_bytes, middle_bytes_shifted);
		__m128i result = _mm_or_si128(low_middle, high_bytes_shifted);
		*prev = PrefixSum(result, *prev);
		_mm_storeu_si128(mout, *prev);

		return consumed;
	}

	*ints_read = 2;

	__m128i data_bits = _mm_and_si128(initial, _mm_set1_epi8(0x7F));
	__m128i bytes_to_decode = _mm_shuffle_epi8(data_bits, shuffle_vector);
	__m128i split_bytes = _mm_mullo_epi16(bytes_to_decode,
			_mm_setr_epi16(128, 64, 32, 16, 128, 64, 32, 16));
	__m128i shifted_split_bytes = _mm_slli_epi64(split_bytes, 8);
	__m128i recombined = _mm_or_si128(split_bytes, shifted_split_bytes);
	__m128i low_byte = _mm_srli_epi64(bytes_to_decode, 56);
	__m128i result_evens = _mm_or_si128(recombined, low_byte);
	__m128i result = _mm_shuffle_epi8(result_evens,
			_mm_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, -1, -1, -1, -1, -1, -1, -1,
					-1));
	*prev = PrefixSum2ints(result, *prev);
	_mm_storeu_si128(mout, *prev);
	return consumed;
}


// len_signed : number of ints we want to decode
size_t masked_vbyte_decode_delta(const uint8_t* in, uint32_t* out,
		uint64_t length, uint32_t prev) {
	//uint64_t length = (uint64_t) len_signed; // number of ints we want to decode
	size_t consumed = 0; // number of bytes read
	__m128i mprev = _mm_set1_epi32(prev);
	uint64_t count = 0; // how many integers we have read so far

	uint64_t sig = 0;
	int availablebytes = 0;
	if (96 < length) {
		size_t scanned = 0;


#ifdef __AVX2__
		__m256i low = _mm256_loadu_si256((__m256i *)(in + scanned));
		uint32_t lowSig = _mm256_movemask_epi8(low);
#else
		__m128i low1 = _mm_loadu_si128((__m128i *) (in + scanned));
		uint32_t lowSig1 = _mm_movemask_epi8(low1);
		__m128i low2 = _mm_loadu_si128((__m128i *) (in + scanned + 16));
		uint32_t lowSig2 = _mm_movemask_epi8(low2);
		uint32_t lowSig = lowSig2 << 16;
		lowSig |= lowSig1;
#endif

		// excess verbosity to avoid problems with sign extension on conversions
		// better to think about what's happening and make it clearer
		__m128i high = _mm_loadu_si128((__m128i *) (in + scanned + 32));
		uint32_t highSig = _mm_movemask_epi8(high);
		uint64_t nextSig = highSig;
		nextSig <<= 32;
		nextSig |= lowSig;
		scanned += 48;

		do {
			uint64_t thisSig = nextSig;

#ifdef __AVX2__
			low = _mm256_loadu_si256((__m256i *)(in + scanned));
			lowSig = _mm256_movemask_epi8(low);
#else
			low1 = _mm_loadu_si128((__m128i *) (in + scanned));
			lowSig1 = _mm_movemask_epi8(low1);
			low2 = _mm_loadu_si128((__m128i *) (in + scanned + 16));
			lowSig2 = _mm_movemask_epi8(low2);
			lowSig = lowSig2 << 16;
			lowSig |= lowSig1;
#endif

			high = _mm_loadu_si128((__m128i *) (in + scanned + 32));
			highSig = _mm_movemask_epi8(high);
			nextSig = highSig;
			nextSig <<= 32;
			nextSig |= lowSig;

			uint64_t remaining = scanned - (consumed + 48);
			sig = (thisSig << remaining) | sig;

			uint64_t reload = scanned - 16;
			scanned += 48;

			// need to reload when less than 16 scanned bytes remain in sig
			while (consumed < reload) {
				uint64_t ints_read;
				uint64_t bytes = masked_vbyte_read_group_delta(in + consumed,
						out + count, sig, &ints_read, &mprev);
				sig >>= bytes;

				// seems like this might force the compiler to prioritize shifting sig >>= bytes
				if (sig == 0xFFFFFFFFFFFFFFFF)
					return 0; // fake check to force earliest evaluation

				consumed += bytes;
				count += ints_read;
			}
		} while (count + 112 < length);  // 112 == 48 + 48 ahead for scanning + up to 16 remaining in sig
		sig = (nextSig << (scanned - consumed - 48)) | sig;
		availablebytes = scanned - consumed;
	}
	while (availablebytes + count < length) {
		if (availablebytes < 16) {
			if (availablebytes + count + 31 < length) {
#ifdef __AVX2__
				uint64_t newsigavx = (uint32_t) _mm256_movemask_epi8(_mm256_loadu_si256((__m256i *)(in + availablebytes + consumed)));
				sig |= (newsigavx << availablebytes);
#else
				uint64_t newsig = _mm_movemask_epi8(
						_mm_lddqu_si128(
								(const __m128i *) (in + availablebytes
										+ consumed)));
				uint64_t newsig2 = _mm_movemask_epi8(
						_mm_lddqu_si128(
								(const __m128i *) (in + availablebytes + 16
										+ consumed)));
				sig |= (newsig << availablebytes)
						| (newsig2 << (availablebytes + 16));
#endif
				availablebytes += 32;
			} else if (availablebytes + count + 15 < length) {
				int newsig = _mm_movemask_epi8(
						_mm_lddqu_si128(
								(const __m128i *) (in + availablebytes
										+ consumed)));
				sig |= newsig << availablebytes;
				availablebytes += 16;
			} else {
				break;
			}
		}
		uint64_t ints_read;
		uint64_t eaten = masked_vbyte_read_group_delta(in + consumed, out + count,
				sig, &ints_read, &mprev);
		consumed += eaten;
		availablebytes -= eaten;
		sig >>= eaten;
		count += ints_read;
	}
	prev = _mm_extract_epi32(mprev, 3);
	for (; count < length; count++) {
		consumed += read_int_delta(in + consumed, out + count, &prev);
	}
	return consumed;
}

size_t read_ints_delta(const uint8_t* in, uint32_t* out, int length,
		uint32_t prev) {
	__m128i mprev = _mm_set1_epi32(prev);
	size_t consumed = 0;
	int count;
	for (count = 0; count + 15 < length;) {
		int ints_read;
		consumed += read_int_group_delta(in + consumed, out + count, &ints_read,
				&mprev);
		count += ints_read;
	}
	prev = _mm_extract_epi32(mprev, 3);
	for (; count < length; count++) {
		consumed += read_int_delta(in + consumed, out + count, &prev);
	}
	return consumed;
}



// inputsize : number of input bytes we want to decode
// returns the number of written ints
size_t masked_vbyte_decode_fromcompressedsize_delta(const uint8_t* in, uint32_t* out,
		size_t inputsize, uint32_t prev) {
	size_t consumed = 0; // number of bytes read
	uint32_t * initout = out;
	__m128i mprev = _mm_set1_epi32(prev);
	uint64_t sig = 0;
	int availablebytes = 0;
	if (96 < inputsize) {
		size_t scanned = 0;


#ifdef __AVX2__
		__m256i low = _mm256_loadu_si256((__m256i *)(in + scanned));
		uint32_t lowSig = _mm256_movemask_epi8(low);
#else
		__m128i low1 = _mm_loadu_si128((__m128i *) (in + scanned));
		uint32_t lowSig1 = _mm_movemask_epi8(low1);
		__m128i low2 = _mm_loadu_si128((__m128i *) (in + scanned + 16));
		uint32_t lowSig2 = _mm_movemask_epi8(low2);
		uint32_t lowSig = lowSig2 << 16;
		lowSig |= lowSig1;
#endif

		// excess verbosity to avoid problems with sign extension on conversions
		// better to think about what's happening and make it clearer
		__m128i high = _mm_loadu_si128((__m128i *) (in + scanned + 32));
		uint32_t highSig = _mm_movemask_epi8(high);
		uint64_t nextSig = highSig;
		nextSig <<= 32;
		nextSig |= lowSig;
		scanned += 48;

		do {
			uint64_t thisSig = nextSig;

#ifdef __AVX2__
			low = _mm256_loadu_si256((__m256i *)(in + scanned));
			lowSig = _mm256_movemask_epi8(low);
#else
			low1 = _mm_loadu_si128((__m128i *) (in + scanned));
			lowSig1 = _mm_movemask_epi8(low1);
			low2 = _mm_loadu_si128((__m128i *) (in + scanned + 16));
			lowSig2 = _mm_movemask_epi8(low2);
			lowSig = lowSig2 << 16;
			lowSig |= lowSig1;
#endif

			high = _mm_loadu_si128((__m128i *) (in + scanned + 32));
			highSig = _mm_movemask_epi8(high);
			nextSig = highSig;
			nextSig <<= 32;
			nextSig |= lowSig;

			uint64_t remaining = scanned - (consumed + 48);
			sig = (thisSig << remaining) | sig;

			uint64_t reload = scanned - 16;
			scanned += 48;

			// need to reload when less than 16 scanned bytes remain in sig
			while (consumed < reload) {
				uint64_t ints_read;
				uint64_t bytes = masked_vbyte_read_group_delta(in + consumed,
						out, sig, &ints_read, &mprev);
				sig >>= bytes;

				// seems like this might force the compiler to prioritize shifting sig >>= bytes
				if (sig == 0xFFFFFFFFFFFFFFFF)
					return 0; // fake check to force earliest evaluation

				consumed += bytes;
				out += ints_read;
			}
		} while (scanned + 112 < inputsize);  // 112 == 48 + 48 ahead for scanning + up to 16 remaining in sig
		sig = (nextSig << (scanned - consumed - 48)) | sig;
		availablebytes = scanned - consumed;
	}
	while (1) {
		if (availablebytes < 16) {
			if (availablebytes + consumed + 31 < inputsize) {
#ifdef __AVX2__
				uint64_t newsigavx = (uint32_t) _mm256_movemask_epi8(_mm256_loadu_si256((__m256i *)(in + availablebytes + consumed)));
				sig |= (newsigavx << availablebytes);
#else
				uint64_t newsig = _mm_movemask_epi8(
						_mm_lddqu_si128(
								(const __m128i *) (in + availablebytes
										+ consumed)));
				uint64_t newsig2 = _mm_movemask_epi8(
						_mm_lddqu_si128(
								(const __m128i *) (in + availablebytes + 16
										+ consumed)));
				sig |= (newsig << availablebytes)
						| (newsig2 << (availablebytes + 16));
#endif
				availablebytes += 32;
			} else if(availablebytes + consumed + 15 < inputsize ) {
				int newsig = _mm_movemask_epi8(
						_mm_lddqu_si128(
								(const __m128i *) (in + availablebytes
										+ consumed)));
				sig |= newsig << availablebytes;
				availablebytes += 16;
			} else {
				break;
			}
		}
		uint64_t ints_read;
		uint64_t bytes = masked_vbyte_read_group_delta(in + consumed, out,
				sig, &ints_read, &mprev);
		consumed += bytes;
		availablebytes -= bytes;
		sig >>= bytes;
		out += ints_read;
	}
	prev = _mm_extract_epi32(mprev, 3);
	while (consumed < inputsize) {
		unsigned int shift = 0;
		for (uint32_t v = 0; consumed < inputsize; shift += 7) {
			uint8_t c = in[consumed++];
			if ((c & 128) == 0) {
				uint32_t delta = v + ((uint32_t)c << shift);
				prev += delta;
				*out++ = prev;
				break;
			} else {
				v += (uint32_t)(c & 127) << shift;
			}
		}
	}
	return out - initout;
}



static const int8_t ALIGNED(16) shuffle_mask_bytes1[16 * 16 ]  = {
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
    4, 5, 6, 7, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
    8, 9, 10, 11, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
    0, 1, 2, 3, 8, 9, 10, 11, 8, 9, 10, 11, 12, 13, 14, 15,
    4, 5, 6, 7, 8, 9, 10, 11, 8, 9, 10, 11, 12, 13, 14, 15,
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
    12, 13, 14, 15, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
    0, 1, 2, 3, 12, 13, 14, 15, 8, 9, 10, 11, 12, 13, 14, 15,
    4, 5, 6, 7, 12, 13, 14, 15, 8, 9, 10, 11, 12, 13, 14, 15,
    0, 1, 2, 3, 4, 5, 6, 7, 12, 13, 14, 15, 12, 13, 14, 15,
    8, 9, 10, 11, 12, 13, 14, 15, 8, 9, 10, 11, 12, 13, 14, 15,
    0, 1, 2, 3, 8, 9, 10, 11, 12, 13, 14, 15, 12, 13, 14, 15,
    4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 12, 13, 14, 15,
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
};

static const __m128i *shuffle_mask = (__m128i *) shuffle_mask_bytes1;

/* perform a lower-bound search for |key| in |out|; the resulting uint32
* is stored in |*presult|.*/
#define CHECK_AND_INCREMENT(i, out, key, presult)                           \
      do {                                                                  \
        __m128i tmpout = _mm_sub_epi32(out, conversion);                    \
        uint32_t mmask = _mm_movemask_ps(_mm_castsi128_ps(_mm_cmplt_epi32(tmpout, key4))); \
        if (mmask != 15) {                                                   \
          __m128i pp = _mm_shuffle_epi8(out, shuffle_mask[mmask ^ 15]);       \
          int offset;                                                       \
          SIMDCOMP_CTZ(offset, mmask ^ 15);                            \
          *presult = _mm_cvtsi128_si32(pp);                                  \
          return (i + offset);                                              \
        }                                                                   \
        i += 4;                                                             \
      } while (0)


/* perform a lower-bound search for |key| in |out|; the resulting uint32
* is stored in |*presult|.*/
#define CHECK_AND_INCREMENT_2(i, out, key, presult)                           \
      do {                                                                  \
        __m128i tmpout = _mm_sub_epi32(out, conversion);                    \
        uint32_t mmask = 3 & _mm_movemask_ps(_mm_castsi128_ps(_mm_cmplt_epi32(tmpout, key4))); \
        if (mmask != 3) {                                                   \
          __m128i pp = _mm_shuffle_epi8(out, shuffle_mask[mmask ^ 3]);       \
          int offset;                                                       \
          SIMDCOMP_CTZ(offset, mmask ^ 3);                            \
          *presult = _mm_cvtsi128_si32(pp);                                  \
          return (i + offset);                                              \
        }                                                                   \
        i += 2;                                                             \
      } while (0)

static int masked_vbyte_search_group_delta(const uint8_t *in, uint64_t *p,
        uint64_t mask, uint64_t *ints_read, __m128i *prev,
        int i, uint32_t key, uint32_t *presult) {
    __m128i initial = _mm_lddqu_si128((const __m128i *) (in));
    __m128i conversion = _mm_set1_epi32(2147483648U);
    __m128i key4 = _mm_set1_epi32(key - 2147483648U);

    if (!(mask & 0xFFFF)) {
        __m128i result = _mm_cvtepi8_epi32(initial);
        *prev = PrefixSum(result, *prev);
        CHECK_AND_INCREMENT(i, *prev, key, presult);
        initial = _mm_srli_si128(initial, 4);
        result = _mm_cvtepi8_epi32(initial);
        *prev = PrefixSum(result, *prev);
        CHECK_AND_INCREMENT(i, *prev, key, presult);
        initial = _mm_srli_si128(initial, 4);
        result = _mm_cvtepi8_epi32(initial);
        *prev = PrefixSum(result, *prev);
        CHECK_AND_INCREMENT(i, *prev, key, presult);
        initial = _mm_srli_si128(initial, 4);
        result = _mm_cvtepi8_epi32(initial);
        *prev = PrefixSum(result, *prev);
        CHECK_AND_INCREMENT(i, *prev, key, presult);
        *ints_read = 16;
        *p = 16;
        return (-1);
    }

    uint32_t low_12_bits = mask & 0xFFF;
    // combine index and bytes consumed into a single lookup
    index_bytes_consumed combined = combined_lookup[low_12_bits];
    uint64_t consumed = combined.bytes_consumed;
    uint8_t index = combined.index;

    __m128i shuffle_vector = vectors[index];
    //	__m128i shuffle_vector = {0, 0};  // speed check: 20% faster at large, less at small

    if (index < 64) {
        *ints_read = 6;
        __m128i bytes_to_decode = _mm_shuffle_epi8(initial, shuffle_vector);
        __m128i low_bytes = _mm_and_si128(bytes_to_decode,
                                          _mm_set1_epi16(0x007F));
        __m128i high_bytes = _mm_and_si128(bytes_to_decode,
                                           _mm_set1_epi16(0x7F00));
        __m128i high_bytes_shifted = _mm_srli_epi16(high_bytes, 1);
        __m128i packed_result = _mm_or_si128(low_bytes, high_bytes_shifted);
        __m128i unpacked_result_a = _mm_and_si128(packed_result,
                                    _mm_set1_epi32(0x0000FFFF));
        *prev = PrefixSum(unpacked_result_a, *prev);
        CHECK_AND_INCREMENT(i, *prev, key, presult);
        __m128i unpacked_result_b = _mm_srli_epi32(packed_result, 16);
        *prev = PrefixSum2ints(unpacked_result_b, *prev);
        //_mm_storel_epi64(&out, *prev);
        CHECK_AND_INCREMENT_2(i, *prev, key, presult);
        *p = consumed;
        return (-1);
    }
    if (index < 145) {

        *ints_read = 4;

        __m128i bytes_to_decode = _mm_shuffle_epi8(initial, shuffle_vector);
        __m128i low_bytes = _mm_and_si128(bytes_to_decode,
                                          _mm_set1_epi32(0x0000007F));
        __m128i middle_bytes = _mm_and_si128(bytes_to_decode,
                                             _mm_set1_epi32(0x00007F00));
        __m128i high_bytes = _mm_and_si128(bytes_to_decode,
                                           _mm_set1_epi32(0x007F0000));
        __m128i middle_bytes_shifted = _mm_srli_epi32(middle_bytes, 1);
        __m128i high_bytes_shifted = _mm_srli_epi32(high_bytes, 2);
        __m128i low_middle = _mm_or_si128(low_bytes, middle_bytes_shifted);
        __m128i result = _mm_or_si128(low_middle, high_bytes_shifted);
        *prev = PrefixSum(result, *prev);
        CHECK_AND_INCREMENT(i, *prev, key, presult);
        *p = consumed;
        return (-1);
    }

    *ints_read = 2;

    __m128i data_bits = _mm_and_si128(initial, _mm_set1_epi8(0x7F));
    __m128i bytes_to_decode = _mm_shuffle_epi8(data_bits, shuffle_vector);
    __m128i split_bytes = _mm_mullo_epi16(bytes_to_decode,
                                          _mm_setr_epi16(128, 64, 32, 16, 128, 64, 32, 16));
    __m128i shifted_split_bytes = _mm_slli_epi64(split_bytes, 8);
    __m128i recombined = _mm_or_si128(split_bytes, shifted_split_bytes);
    __m128i low_byte = _mm_srli_epi64(bytes_to_decode, 56);
    __m128i result_evens = _mm_or_si128(recombined, low_byte);
    __m128i result = _mm_shuffle_epi8(result_evens,
                                      _mm_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, -1, -1, -1, -1, -1, -1, -1,
                                              -1));
    *prev = PrefixSum2ints(result, *prev);
    //_mm_storel_epi64(&out, *prev);
    CHECK_AND_INCREMENT_2(i, *prev, key, presult);
    *p = consumed;
    return (-1);
}



// returns the index of the matching key
int masked_vbyte_search_delta(const uint8_t *in, uint64_t length, uint32_t prev,
                              uint32_t key, uint32_t *presult) {
    size_t consumed = 0; // number of bytes read
    __m128i mprev = _mm_set1_epi32(prev);
    uint64_t count = 0; // how many integers we have read so far
    uint64_t sig = 0;
    int availablebytes = 0;
    if (96 < length) {
        size_t scanned = 0;

#ifdef __AVX2__
        __m256i low = _mm256_loadu_si256((__m256i *)(in + scanned));
        uint32_t lowSig = _mm256_movemask_epi8(low);
#else
        __m128i low1 = _mm_loadu_si128((__m128i *) (in + scanned));
        uint32_t lowSig1 = _mm_movemask_epi8(low1);
        __m128i low2 = _mm_loadu_si128((__m128i *) (in + scanned + 16));
        uint32_t lowSig2 = _mm_movemask_epi8(low2);
        uint32_t lowSig = lowSig2 << 16;
        lowSig |= lowSig1;
#endif

        // excess verbosity to avoid problems with sign extension on conversions
        // better to think about what's happening and make it clearer
        __m128i high = _mm_loadu_si128((__m128i *) (in + scanned + 32));
        uint32_t highSig = _mm_movemask_epi8(high);
        uint64_t nextSig = highSig;
        nextSig <<= 32;
        nextSig |= lowSig;
        scanned += 48;

        do {
            uint64_t thisSig = nextSig;

#ifdef __AVX2__
            low = _mm256_loadu_si256((__m256i *)(in + scanned));
            lowSig = _mm256_movemask_epi8(low);
#else
            low1 = _mm_loadu_si128((__m128i *) (in + scanned));
            lowSig1 = _mm_movemask_epi8(low1);
            low2 = _mm_loadu_si128((__m128i *) (in + scanned + 16));
            lowSig2 = _mm_movemask_epi8(low2);
            lowSig = lowSig2 << 16;
            lowSig |= lowSig1;
#endif

            high = _mm_loadu_si128((__m128i *) (in + scanned + 32));
            highSig = _mm_movemask_epi8(high);
            nextSig = highSig;
            nextSig <<= 32;
            nextSig |= lowSig;

            uint64_t remaining = scanned - (consumed + 48);
            sig = (thisSig << remaining) | sig;

            uint64_t reload = scanned - 16;
            scanned += 48;

            // need to reload when less than 16 scanned bytes remain in sig
            while (consumed < reload) {
                uint64_t ints_read = 0, bytes = 0;
                int ret = masked_vbyte_search_group_delta(in + consumed, &bytes,
                          sig, &ints_read, &mprev,
                          count, key, presult);
                if (ret >= 0)
                    return (ret);
                sig >>= bytes;

                // seems like this might force the compiler to prioritize shifting sig >>= bytes
                if (sig == 0xFFFFFFFFFFFFFFFF)
                    return 0; // fake check to force earliest evaluation

                consumed += bytes;
                count += ints_read;
            }
        } while (count + 112 < length);  // 112 == 48 + 48 ahead for scanning + up to 16 remaining in sig
        sig = (nextSig << (scanned - consumed - 48)) | sig;
        availablebytes = scanned - consumed;
    }

    while (availablebytes + count < length) {
        if (availablebytes < 16) break;

        uint64_t ints_read = 0, bytes = 0;
        int ret = masked_vbyte_search_group_delta(in + consumed, &bytes,
                  sig, &ints_read, &mprev, count, key, presult);
        if (ret >= 0)
            return (ret);
        consumed += bytes;
        availablebytes -= bytes;
        sig >>= bytes;
        count += ints_read;
    }
    prev = _mm_extract_epi32(mprev, 3);
    for (; count < length; count++) {
        uint32_t out;
        consumed += read_int_delta(in + consumed, &out, &prev);
        if (key <= prev) {
            *presult = prev;
            return (count);
        }
    }

    *presult = key + 1;
    return length;
}

static const int8_t ALIGNED(16) shuffle_mask_bytes2[16 * 16 ] = {
    0,1,2,3,0,0,0,0,0,0,0,0,0,0,0,0,
    4,5,6,7,0,0,0,0,0,0,0,0,0,0,0,0,
    8,9,10,11,0,0,0,0,0,0,0,0,0,0,0,0,
    12,13,14,15,0,0,0,0,0,0,0,0,0,0,0,0,
};

static const __m128i *shuffle_mask_extract = (__m128i *) shuffle_mask_bytes2;

static uint32_t branchlessextract (__m128i out, int i)  {
    return _mm_cvtsi128_si32(_mm_shuffle_epi8(out,shuffle_mask_extract[i]));
}

#define CHECK_SELECT(i, out, slot, presult)                                 \
            i += 4;                                                         \
            if (i > slot) {                                                 \
              *presult = branchlessextract (out, slot - (i - 4));           \
              return (1);                                                \
            }


#define CHECK_SELECT_2(i, out, slot, presult)                                 \
            i += 2;                                                         \
            if (i > slot) {                                                 \
              *presult = branchlessextract (out, slot - (i - 2));           \
              return (1);                                                \
            }

static int masked_vbyte_select_group_delta(const uint8_t *in, uint64_t *p,
        uint64_t mask, uint64_t *ints_read, __m128i *prev,
        int slot, uint32_t *presult) {
    __m128i initial = _mm_lddqu_si128((const __m128i *) (in));
    int i = 0;

    if (!(mask & 0xFFFF)) {
        __m128i result = _mm_cvtepi8_epi32(initial);
        *prev = PrefixSum(result, *prev);
        CHECK_SELECT(i, *prev, slot, presult);
        initial = _mm_srli_si128(initial, 4);
        result = _mm_cvtepi8_epi32(initial);
        *prev = PrefixSum(result, *prev);
        CHECK_SELECT(i, *prev, slot, presult);
        initial = _mm_srli_si128(initial, 4);
        result = _mm_cvtepi8_epi32(initial);
        *prev = PrefixSum(result, *prev);
        CHECK_SELECT(i, *prev, slot, presult);
        initial = _mm_srli_si128(initial, 4);
        result = _mm_cvtepi8_epi32(initial);
        *prev = PrefixSum(result, *prev);
        CHECK_SELECT(i, *prev, slot, presult);
        *ints_read = 16;
        *p = 16;
        return (0);
    }

    uint32_t low_12_bits = mask & 0xFFF;
    // combine index and bytes consumed into a single lookup
    index_bytes_consumed combined = combined_lookup[low_12_bits];
    uint64_t consumed = combined.bytes_consumed;
    uint8_t index = combined.index;

    __m128i shuffle_vector = vectors[index];
    //	__m128i shuffle_vector = {0, 0};  // speed check: 20% faster at large, less at small

    if (index < 64) {
        *ints_read = 6;
        __m128i bytes_to_decode = _mm_shuffle_epi8(initial, shuffle_vector);
        __m128i low_bytes = _mm_and_si128(bytes_to_decode,
                                          _mm_set1_epi16(0x007F));
        __m128i high_bytes = _mm_and_si128(bytes_to_decode,
                                           _mm_set1_epi16(0x7F00));
        __m128i high_bytes_shifted = _mm_srli_epi16(high_bytes, 1);
        __m128i packed_result = _mm_or_si128(low_bytes, high_bytes_shifted);
        __m128i unpacked_result_a = _mm_and_si128(packed_result,
                                    _mm_set1_epi32(0x0000FFFF));
        *prev = PrefixSum(unpacked_result_a, *prev);
        CHECK_SELECT(i, *prev, slot, presult);
        __m128i unpacked_result_b = _mm_srli_epi32(packed_result, 16);
        *prev = PrefixSum2ints(unpacked_result_b, *prev);
        //_mm_storel_epi64(&out, *prev);
        CHECK_SELECT_2(i, *prev, slot, presult);
        *p = consumed;
        return (0);
    }
    if (index < 145) {

        *ints_read = 4;

        __m128i bytes_to_decode = _mm_shuffle_epi8(initial, shuffle_vector);
        __m128i low_bytes = _mm_and_si128(bytes_to_decode,
                                          _mm_set1_epi32(0x0000007F));
        __m128i middle_bytes = _mm_and_si128(bytes_to_decode,
                                             _mm_set1_epi32(0x00007F00));
        __m128i high_bytes = _mm_and_si128(bytes_to_decode,
                                           _mm_set1_epi32(0x007F0000));
        __m128i middle_bytes_shifted = _mm_srli_epi32(middle_bytes, 1);
        __m128i high_bytes_shifted = _mm_srli_epi32(high_bytes, 2);
        __m128i low_middle = _mm_or_si128(low_bytes, middle_bytes_shifted);
        __m128i result = _mm_or_si128(low_middle, high_bytes_shifted);
        *prev = PrefixSum(result, *prev);
        CHECK_SELECT(i, *prev, slot, presult);
        *p = consumed;
        return (0);
    }

    *ints_read = 2;

    __m128i data_bits = _mm_and_si128(initial, _mm_set1_epi8(0x7F));
    __m128i bytes_to_decode = _mm_shuffle_epi8(data_bits, shuffle_vector);
    __m128i split_bytes = _mm_mullo_epi16(bytes_to_decode,
                                          _mm_setr_epi16(128, 64, 32, 16, 128, 64, 32, 16));
    __m128i shifted_split_bytes = _mm_slli_epi64(split_bytes, 8);
    __m128i recombined = _mm_or_si128(split_bytes, shifted_split_bytes);
    __m128i low_byte = _mm_srli_epi64(bytes_to_decode, 56);
    __m128i result_evens = _mm_or_si128(recombined, low_byte);
    __m128i result = _mm_shuffle_epi8(result_evens,
                                      _mm_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, -1, -1, -1, -1, -1, -1, -1,
                                              -1));
    *prev = PrefixSum2ints(result, *prev);
    //_mm_storel_epi64(&out, *prev);
    CHECK_SELECT_2(i, *prev, slot, presult);
    *p = consumed;
    return (0);
}



uint32_t masked_vbyte_select_delta(const uint8_t *in, uint64_t length,
                                   uint32_t prev, size_t slot) {
    size_t consumed = 0; // number of bytes read
    __m128i mprev = _mm_set1_epi32(prev);
    uint64_t count = 0; // how many integers we have read so far
    uint64_t sig = 0;
    int availablebytes = 0;
    if (96 < length) {
        size_t scanned = 0;

#ifdef __AVX2__
        __m256i low = _mm256_loadu_si256((__m256i *)(in + scanned));
        uint32_t lowSig = _mm256_movemask_epi8(low);
#else
        __m128i low1 = _mm_loadu_si128((__m128i *) (in + scanned));
        uint32_t lowSig1 = _mm_movemask_epi8(low1);
        __m128i low2 = _mm_loadu_si128((__m128i *) (in + scanned + 16));
        uint32_t lowSig2 = _mm_movemask_epi8(low2);
        uint32_t lowSig = lowSig2 << 16;
        lowSig |= lowSig1;
#endif

        // excess verbosity to avoid problems with sign extension on conversions
        // better to think about what's happening and make it clearer
        __m128i high = _mm_loadu_si128((__m128i *) (in + scanned + 32));
        uint32_t highSig = _mm_movemask_epi8(high);
        uint64_t nextSig = highSig;
        nextSig <<= 32;
        nextSig |= lowSig;
        scanned += 48;

        do {
            uint64_t thisSig = nextSig;

#ifdef __AVX2__
            low = _mm256_loadu_si256((__m256i *)(in + scanned));
            lowSig = _mm256_movemask_epi8(low);
#else
            low1 = _mm_loadu_si128((__m128i *) (in + scanned));
            lowSig1 = _mm_movemask_epi8(low1);
            low2 = _mm_loadu_si128((__m128i *) (in + scanned + 16));
            lowSig2 = _mm_movemask_epi8(low2);
            lowSig = lowSig2 << 16;
            lowSig |= lowSig1;
#endif

            high = _mm_loadu_si128((__m128i *) (in + scanned + 32));
            highSig = _mm_movemask_epi8(high);
            nextSig = highSig;
            nextSig <<= 32;
            nextSig |= lowSig;

            uint64_t remaining = scanned - (consumed + 48);
            sig = (thisSig << remaining) | sig;

            uint64_t reload = scanned - 16;
            scanned += 48;

            // need to reload when less than 16 scanned bytes remain in sig
            while (consumed < reload) {
                uint32_t result;
                uint64_t ints_read, bytes;
                if (masked_vbyte_select_group_delta(in + consumed, &bytes,
                                                    sig, &ints_read, &mprev,
                                                    slot  - count, &result)) {
                    return (result);
                }
                sig >>= bytes;

                // seems like this might force the compiler to prioritize shifting sig >>= bytes
                if (sig == 0xFFFFFFFFFFFFFFFF)
                    return 0; // fake check to force earliest evaluation

                consumed += bytes;
                count += ints_read;
            }
        } while (count + 112 < length);  // 112 == 48 + 48 ahead for scanning + up to 16 remaining in sig
        sig = (nextSig << (scanned - consumed - 48)) | sig;
        availablebytes = scanned - consumed;
    }
    while (availablebytes + count < length) {
        if (availablebytes < 16) {
            if (availablebytes + count + 31 < length) {
#ifdef __AVX2__
                uint64_t newsigavx = (uint32_t) _mm256_movemask_epi8(_mm256_loadu_si256((__m256i *)(in + availablebytes + consumed)));
                sig |= (newsigavx << availablebytes);
#else
                uint64_t newsig = _mm_movemask_epi8(
                                      _mm_lddqu_si128(
                                          (const __m128i *) (in + availablebytes
                                                  + consumed)));
                uint64_t newsig2 = _mm_movemask_epi8(
                                       _mm_lddqu_si128(
                                           (const __m128i *) (in + availablebytes + 16
                                                   + consumed)));
                sig |= (newsig << availablebytes)
                       | (newsig2 << (availablebytes + 16));
#endif
                availablebytes += 32;
            } else if (availablebytes + count + 15 < length) {
                int newsig = _mm_movemask_epi8(
                                 _mm_lddqu_si128(
                                     (const __m128i *) (in + availablebytes
                                                        + consumed)));
                sig |= newsig << availablebytes;
                availablebytes += 16;
            } else {
                break;
            }
        }

        uint32_t result;
        uint64_t ints_read, bytes;
        if (masked_vbyte_select_group_delta(in + consumed, &bytes,
                                            sig, &ints_read, &mprev,
                                            slot  - count, &result)) {
            return (result);
        }
        consumed += bytes;
        availablebytes -= bytes;
        sig >>= bytes;
        count += ints_read;
    }

    prev = _mm_extract_epi32(mprev, 3);
    for (; count < slot + 1; count++) {
        uint32_t out;
        consumed += read_int_delta(in + consumed, &out, &prev);
    }

    return prev;
}
