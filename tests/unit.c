#include <stdio.h>
#include <stdlib.h>

#include "varintencode.h"
#include "varintdecode.h"

int main() {
	int N = 4096;
	uint32_t * datain = malloc(N * sizeof(uint32_t));
	uint8_t * compressedbuffer = malloc(2 * N * sizeof(uint32_t));
	uint32_t * recovdata = malloc(N * sizeof(uint32_t));

	for (int length = 0; length <= N; ) {
		printf("length = %d \n",length);
		printf("Regular VByte \n");
		for (uint32_t gap = 1; gap <= 387420489; gap *= 3) {
			for (int k = 0; k < length; ++k)
				datain[k] = gap;
			size_t compsize = vbyte_encode(datain, length, compressedbuffer);
			size_t usedbytes = masked_vbyte_decode(compressedbuffer, recovdata,
					length);
			if (compsize != usedbytes) {
				printf("[masked_vbyte_decode] code is buggy gap = %d, size mismatch %d %d \n",(int) gap, (int) compsize, (int) usedbytes);
				return -1;
			}
			for (int k = 0; k < length; ++k) {
				if (recovdata[k] != datain[k]) {
					printf("[masked_vbyte_decode] code is buggy gap = %d\n", (int) gap);
					return -1;
				}
			}
			size_t decodedints = masked_vbyte_decode_fromcompressedsize(compressedbuffer, recovdata,
					compsize);
			if (decodedints != (size_t) length) {
				printf("[masked_vbyte_decode_fromcompressedsize] code is buggy gap = %d, size mismatch %d %d \n",(int) gap, (int) compsize, (int) usedbytes);
				return -1;
			}
			for (int k = 0; k < length; ++k) {
				if (recovdata[k] != datain[k]) {
					printf("[masked_vbyte_decode_fromcompressedsize] code is buggy gap = %d\n",(int) gap);
					return -1;
				}
			}

		}
		printf("Delta VByte \n");
		for (size_t gap = 1; gap <= 531441; gap *= 3) {
			for (int k = 0; k < length; ++k)
				datain[k] = gap * k;
			size_t compsize = vbyte_encode_delta(datain, length, compressedbuffer,0);
			size_t usedbytes = masked_vbyte_decode_delta(compressedbuffer, recovdata,
					length,0);
			if (compsize != usedbytes) {
				printf("[masked_vbyte_decode_delta] code is buggy gap = %d, size mismatch %d %d \n",(int) gap, (int) compsize, (int) usedbytes);
				return -1;
			}
			for (int k = 0; k < length; ++k) {
				if (recovdata[k] != datain[k]) {
					printf("[masked_vbyte_decode_delta] code is buggy gap = %d\n", (int) gap);
					return -1;
				}
			}
			size_t decodedints = masked_vbyte_decode_fromcompressedsize_delta(compressedbuffer, recovdata,
					compsize,0);
			if (decodedints != (size_t) length) {
				printf("[masked_vbyte_decode_fromcompressedsize_delta] code is buggy gap = %d, size mismatch %d %d \n",(int) gap, (int) compsize, (int) usedbytes);
				return -1;
			}
			for (int k = 0; k < length; ++k) {
				if (recovdata[k] != datain[k]) {
					printf("[masked_vbyte_decode_fromcompressedsize_delta] code is buggy gap = %d\n",(int) gap);
					return -1;
				}
			}

		}


		if(length < 128)
			++length;
		else {
			length *= 2;
		}
	}
	printf("Mixed lengths \n");
	{
		uint32_t seed = 1;
		for (int k = 0; k < N; ++k) {
			seed = seed * 1664525u + 1013904223u;
			switch (seed % 4u) {
			case 0:
				datain[k] = seed & 127u;
				break;
			case 1:
				datain[k] = 128u + (seed & 16383u);
				break;
			case 2:
				datain[k] = 16384u + (seed & 0x1fffffu);
				break;
			default:
				datain[k] = seed;
				break;
			}
		}
		size_t compsize = vbyte_encode(datain, N, compressedbuffer);
		size_t usedbytes = masked_vbyte_decode(compressedbuffer, recovdata, N);
		if (compsize != usedbytes) {
			printf("[mixed] size mismatch %d %d\n", (int)compsize, (int)usedbytes);
			return -1;
		}
		for (int k = 0; k < N; ++k) {
			if (recovdata[k] != datain[k]) {
				printf("[mixed] decode mismatch at %d\n", k);
				return -1;
			}
		}
		size_t decodedints = masked_vbyte_decode_fromcompressedsize(
		    compressedbuffer, recovdata, compsize);
		if (decodedints != (size_t)N) {
			printf("[mixed] fromcompressedsize count mismatch\n");
			return -1;
		}
		for (int k = 0; k < N; ++k) {
			if (recovdata[k] != datain[k]) {
				printf("[mixed] fromcompressedsize mismatch at %d\n", k);
				return -1;
			}
		}

		uint32_t prev = 0;
		for (int k = 0; k < N; ++k) {
			prev += 1u + (datain[k] & 255u);
			datain[k] = prev;
		}
		compsize = vbyte_encode_delta(datain, N, compressedbuffer, 0);
		usedbytes = masked_vbyte_decode_delta(compressedbuffer, recovdata, N, 0);
		if (compsize != usedbytes) {
			printf("[mixed delta] size mismatch\n");
			return -1;
		}
		for (int k = 0; k < N; ++k) {
			if (recovdata[k] != datain[k]) {
				printf("[mixed delta] decode mismatch at %d\n", k);
				return -1;
			}
		}
		decodedints = masked_vbyte_decode_fromcompressedsize_delta(
		    compressedbuffer, recovdata, compsize, 0);
		if (decodedints != (size_t)N) {
			printf("[mixed delta] fromcompressedsize count mismatch\n");
			return -1;
		}
		for (int k = 0; k < N; ++k) {
			if (recovdata[k] != datain[k]) {
				printf("[mixed delta] fromcompressedsize mismatch at %d\n", k);
				return -1;
			}
		}
		for (int k = 0; k < N; k += 17) {
			uint32_t got = masked_vbyte_select_delta(compressedbuffer, N, 0, (size_t)k);
			if (got != datain[k]) {
				printf("[mixed delta] select mismatch at %d\n", k);
				return -1;
			}
			uint32_t found = 0;
			int pos = masked_vbyte_search_delta(compressedbuffer, N, 0, datain[k],
			                                    &found);
			if (pos != k || found != datain[k]) {
				printf("[mixed delta] search mismatch at %d\n", k);
				return -1;
			}
		}
	}
	printf("High-bit 5-byte tail values \n");
	{
		const uint32_t highvals[] = {0x80000000u, 0x90000001u, 0xFFFFFFFFu};
		const size_t nvals = sizeof(highvals) / sizeof(highvals[0]);
		size_t compsize = vbyte_encode(highvals, nvals, compressedbuffer);
		size_t decodedints = masked_vbyte_decode_fromcompressedsize(
		    compressedbuffer, recovdata, compsize);
		if (decodedints != nvals) {
			printf("[highbit] fromcompressedsize count mismatch\n");
			return -1;
		}
		for (size_t k = 0; k < nvals; ++k) {
			if (recovdata[k] != highvals[k]) {
				printf("[highbit] fromcompressedsize mismatch at %zu\n", k);
				return -1;
			}
		}
		compsize = vbyte_encode_delta(highvals, nvals, compressedbuffer, 0);
		decodedints = masked_vbyte_decode_fromcompressedsize_delta(
		    compressedbuffer, recovdata, compsize, 0);
		if (decodedints != nvals) {
			printf("[highbit delta] fromcompressedsize count mismatch\n");
			return -1;
		}
		for (size_t k = 0; k < nvals; ++k) {
			if (recovdata[k] != highvals[k]) {
				printf("[highbit delta] fromcompressedsize mismatch at %zu\n", k);
				return -1;
			}
		}
	}

	free(datain);
	free(compressedbuffer);
	free(recovdata);
	printf("Code looks good.\n");
	return 0;
}

