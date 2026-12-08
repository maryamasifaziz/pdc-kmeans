/*
 * gen_data.c - make a synthetic K-Means dataset.
 *
 * Usage: ./gen_data <N> <D> <true_k> <output.bin> [seed]
 * Full size: ./gen_data 5000000 32 64 data.bin
 *
 * Picks true_k random cluster centres in [0, 100]^D and scatters N points
 * around them with Gaussian noise (sigma = 3). The random generator is our
 * own (splitmix64), so the same seed gives the same file on every machine.
 */
#include "common.h"

#define SIGMA 3.0
#define CHUNK_POINTS 65536

static uint64_t rng_state;

static uint64_t next_u64(void) /* splitmix64 */
{
    uint64_t z = (rng_state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static double uniform01(void) /* in [0, 1) */
{
    return (next_u64() >> 11) * 0x1.0p-53;
}

static double gaussian(void) /* standard normal, Box-Muller */
{
    static int have_spare = 0;
    static double spare;
    if (have_spare) { have_spare = 0; return spare; }
    double u, v, s;
    do {
        u = 2.0 * uniform01() - 1.0;
        v = 2.0 * uniform01() - 1.0;
        s = u * u + v * v;
    } while (s >= 1.0 || s == 0.0);
    double m = sqrt(-2.0 * log(s) / s);
    spare = v * m;
    have_spare = 1;
    return u * m;
}

int main(int argc, char **argv)
{
    if (argc < 5) {
        fprintf(stderr, "usage: %s <N> <D> <true_k> <output.bin> [seed]\n", argv[0]);
        return 1;
    }
    int64_t N = atoll(argv[1]);
    int32_t D = atoi(argv[2]);
    int true_k = atoi(argv[3]);
    const char *out = argv[4];
    rng_state = argc > 5 ? strtoull(argv[5], NULL, 10) : 42;
    if (N <= 0 || D <= 0 || true_k <= 0) die("N, D and true_k must be positive");

    double *centres = xmalloc((size_t)true_k * D * sizeof(double));
    for (size_t i = 0; i < (size_t)true_k * D; i++) centres[i] = 100.0 * uniform01();

    FILE *f = fopen(out, "wb");
    if (!f) { perror(out); return 1; }
    if (fwrite(&N, sizeof N, 1, f) != 1 || fwrite(&D, sizeof D, 1, f) != 1) die("write failed");

    double *buf = xmalloc((size_t)CHUNK_POINTS * D * sizeof(double));
    for (int64_t done = 0; done < N;) {
        int64_t n = N - done < CHUNK_POINTS ? N - done : CHUNK_POINTS;
        for (int64_t i = 0; i < n; i++) {
            const double *c = centres + (size_t)(next_u64() % (uint64_t)true_k) * D;
            for (int j = 0; j < D; j++) buf[(size_t)i * D + j] = c[j] + SIGMA * gaussian();
        }
        if (fwrite(buf, sizeof(double), (size_t)n * D, f) != (size_t)n * D) die("write failed (disk full?)");
        done += n;
    }
    fclose(f);
    free(buf);
    free(centres);

    double gb = (HEADER_BYTES + (double)N * D * sizeof(double)) / 1e9;
    printf("wrote %s: N=%lld D=%d true_k=%d (%.2f GB)\n", out, (long long)N, D, true_k, gb);
    return 0;
}
