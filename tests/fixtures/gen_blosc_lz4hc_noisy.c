/* Generate `blosc_lz4hc_noisy.bin`: c-blosc 1.21.6's lz4hc frames of noisy
 * byte-shuffled inputs at clevels 1 to 9, as hdf5plugin 6.0.0 builds its
 * blosc filter, against lz4 1.10.0 from c-blosc2's internal-complibs.
 * Each frame comes from `blosc_compress_ctx` with a destination of
 * `nbytes + BLOSC_MAX_OVERHEAD` bytes and one thread. The inputs are not
 * stored: `input` is deterministic and tests/blosc_lz4hc_noisy_bytes.rs
 * builds the same bytes.
 *
 * From an hdf5plugin 6.0.0 checkout, B=lib/c-blosc/blosc and
 * L=lib/c-blosc2/internal-complibs/lz4-1.10.0:
 *
 *   cc -O2 -DHAVE_LZ4 -I$B -I$L gen_blosc_lz4hc_noisy.c $B/blosc.c \
 *      $B/blosclz.c $B/shuffle.c $B/shuffle-generic.c \
 *      $B/bitshuffle-generic.c $B/fastcopy.c $L/lz4.c $L/lz4hc.c -lpthread
 *   ./a.out blosc_lz4hc_noisy.bin
 *
 * Container: per record the little-endian fields u8 clevel, u8 typesize,
 * u16 blocksize, u16 nbytes, u16 frame length, then the frame.
 */
#include <stdint.h>
#include <stdio.h>

#include "blosc.h"

#define NBYTES 4096

/* A ramp with noise up to 40 in each element, little-endian. */
static void input(unsigned char *out, int typesize) {
  uint32_t x = 0x9E3779B9u ^ (uint32_t)typesize;
  int n = NBYTES / typesize;
  for (int i = 0; i < n; i++) {
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    uint64_t v = (uint64_t)(i * 7 / 10 + 1000) + x % 40;
    for (int k = 0; k < typesize; k++)
      out[i * typesize + k] = k < 8 ? (unsigned char)(v >> (8 * k)) : 0;
  }
}

static void put16(FILE *f, int v) {
  fputc(v & 0xFF, f);
  fputc((v >> 8) & 0xFF, f);
}

int main(int argc, char **argv) {
  /* typesize, forced blocksize: byte planes of one block up to
   * MAX_SPLITS, one unsplit stream past it, and small unsplit blocks. */
  static const int cases[][2] = {{2, 0},  {4, 0},   {8, 0},  {16, 0},
                                 {32, 0}, {4, 256}, {8, 256}};
  unsigned char src[NBYTES], dst[NBYTES + BLOSC_MAX_OVERHEAD];
  if (argc != 2) return 2;
  FILE *f = fopen(argv[1], "wb");
  if (!f) return 3;
  for (size_t c = 0; c < sizeof cases / sizeof cases[0]; c++) {
    int typesize = cases[c][0], blocksize = cases[c][1];
    input(src, typesize);
    for (int clevel = 1; clevel <= 9; clevel++) {
      int len = blosc_compress_ctx(clevel, BLOSC_SHUFFLE, typesize, NBYTES, src,
                                   dst, sizeof dst, "lz4hc", blocksize, 1);
      if (len <= 0) return 4;
      fputc(clevel, f);
      fputc(typesize, f);
      put16(f, blocksize);
      put16(f, NBYTES);
      put16(f, len);
      fwrite(dst, 1, len, f);
    }
  }
  return fclose(f) ? 5 : 0;
}
