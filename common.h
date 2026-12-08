/*
 * common.h - helpers shared by gen_data, kmeans_seq and kmeans_hybrid.
 *
 * Dataset file format (binary, little-endian on x86):
 *   int64  N          number of points
 *   int32  D          dimensions per point
 *   double X[N*D]     points, one after another (row-major)
 *
 * Every point has the same size, so point i starts at byte
 *   HEADER_BYTES + i * D * sizeof(double)
 * and any process can fseeko() straight to its own chunk.
 */
#ifndef COMMON_H
#define COMMON_H

#define _FILE_OFFSET_BITS 64 /* 64-bit file offsets: the full file is 1.28 GB */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>
#include <time.h>

#define HEADER_BYTES 12 /* 8-byte N + 4-byte D */

static inline void die(const char *msg)
{
    fprintf(stderr, "error: %s\n", msg);
    exit(1);
}

static inline void *xmalloc(size_t bytes)
{
    void *p = malloc(bytes ? bytes : 1);
    if (!p) die("out of memory");
    return p;
}

static inline void *xcalloc(size_t n, size_t size)
{
    void *p = calloc(n ? n : 1, size);
    if (!p) die("out of memory");
    return p;
}

/* Wall-clock time in seconds (used by the sequential version). */
static inline double now_sec(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

/* Read N and D from the start of the file. */
static inline void read_header(const char *path, int64_t *N, int32_t *D)
{
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    if (fread(N, sizeof(int64_t), 1, f) != 1 || fread(D, sizeof(int32_t), 1, f) != 1)
        die("cannot read dataset header");
    fclose(f);
    if (*N <= 0 || *D <= 0) die("bad dataset header (N or D is not positive)");
}

/* Read points [start, start + n) into buf (n * D doubles). */
static inline void read_points(const char *path, int64_t start, int64_t n, int32_t D, double *buf)
{
    if (n <= 0) return;
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    off_t offset = (off_t)HEADER_BYTES + (off_t)start * D * (off_t)sizeof(double);
    if (fseeko(f, offset, SEEK_SET) != 0) die("fseeko failed");
    size_t want = (size_t)n * (size_t)D;
    if (fread(buf, sizeof(double), want, f) != want) die("short read: file is smaller than its header says");
    fclose(f);
}

/*
 * Deterministic initial centroids: centroid c = point number c * (N / K).
 * Sequential and parallel runs therefore start from exactly the same place.
 */
static inline void init_centroids(const char *path, int64_t N, int32_t D, int K, double *C)
{
    if (K <= 0 || (int64_t)K > N) die("K must be between 1 and N");
    int64_t step = N / K;
    for (int c = 0; c < K; c++)
        read_points(path, (int64_t)c * step, 1, D, C + (size_t)c * D);
}

/* Squared Euclidean distance. No sqrt: the nearest centroid is the same either way. */
static inline double sqdist(const double *a, const double *b, int D)
{
    double s = 0.0;
    for (int j = 0; j < D; j++) {
        double d = a[j] - b[j];
        s += d * d;
    }
    return s;
}

/* Index of the centroid nearest to x; its squared distance goes to *bestd. */
static inline int nearest(const double *x, const double *C, int K, int D, double *bestd)
{
    int best = 0;
    double bd = sqdist(x, C, D);
    for (int c = 1; c < K; c++) {
        double d = sqdist(x, C + (size_t)c * D, D);
        if (d < bd) { bd = d; best = c; }
    }
    *bestd = bd;
    return best;
}

/*
 * Update step: C[c] = sums[c] / counts[c].
 * An empty cluster (count 0) keeps its old centroid instead of dividing by zero.
 * Returns the largest distance any centroid moved (used for the convergence check).
 */
static inline double update_centroids(double *C, const double *sums, const int64_t *counts, int K, int D)
{
    double max_shift = 0.0;
    for (int c = 0; c < K; c++) {
        if (counts[c] == 0) continue;
        double *cc = C + (size_t)c * D;
        double moved = 0.0;
        for (int j = 0; j < D; j++) {
            double v = sums[(size_t)c * D + j] / (double)counts[c];
            double d = v - cc[j];
            moved += d * d;
            cc[j] = v;
        }
        moved = sqrt(moved);
        if (moved > max_shift) max_shift = moved;
    }
    return max_shift;
}

/* Text file: a comment line, "K D inertia", then K rows of D numbers. */
static inline void save_centroids(const char *path, const double *C, int K, int D, double inertia)
{
    FILE *f = fopen(path, "w");
    if (!f) { perror(path); exit(1); }
    fprintf(f, "# K D inertia\n%d %d %.17g\n", K, D, inertia);
    for (int c = 0; c < K; c++) {
        for (int j = 0; j < D; j++)
            fprintf(f, "%.17g%c", C[(size_t)c * D + j], j + 1 < D ? ' ' : '\n');
    }
    fclose(f);
}

#endif /* COMMON_H */
