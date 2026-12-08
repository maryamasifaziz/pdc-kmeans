/*
 * kmeans_seq.c - sequential K-Means baseline. All speedups are measured against this.
 *
 * Usage: ./kmeans_seq <data.bin> <K> <max_iters> [tol] [centroids_out.txt]
 *   tol = 0 means "always run exactly max_iters iterations" (use it for timing).
 *
 * Same initial centroids, same distance function and same compiler flags as
 * kmeans_hybrid, but no MPI and no OpenMP: one loop over all N points.
 */
#include "common.h"

int main(int argc, char **argv)
{
    if (argc < 4) {
        fprintf(stderr, "usage: %s <data.bin> <K> <max_iters> [tol] [centroids_out.txt]\n", argv[0]);
        return 1;
    }
    const char *path = argv[1];
    int K = atoi(argv[2]);
    int max_iters = atoi(argv[3]);
    double tol = argc > 4 ? atof(argv[4]) : 1e-4;
    const char *out = argc > 5 ? argv[5] : NULL;

    int64_t N;
    int32_t D;
    read_header(path, &N, &D);

    double *X = xmalloc((size_t)N * D * sizeof(double));
    read_points(path, 0, N, D, X); /* file reading happens before the clock starts */

    double *C = xmalloc((size_t)K * D * sizeof(double));
    double *sums = xmalloc((size_t)K * D * sizeof(double));
    int64_t *counts = xmalloc((size_t)K * sizeof(int64_t));
    init_centroids(path, N, D, K, C);

    double t0 = now_sec();
    double inertia = 0.0;
    int it = 0;
    while (it < max_iters) {
        memset(sums, 0, (size_t)K * D * sizeof(double));
        memset(counts, 0, (size_t)K * sizeof(int64_t));
        inertia = 0.0;

        /* Assignment step: nearest centroid for every point (~99% of the time). */
        for (int64_t i = 0; i < N; i++) {
            const double *x = X + (size_t)i * D;
            double bestd;
            int best = nearest(x, C, K, D, &bestd);
            inertia += bestd;
            counts[best]++;
            for (int j = 0; j < D; j++) sums[(size_t)best * D + j] += x[j];
        }

        /* Update step: centroid = average of its points. */
        double shift = update_centroids(C, sums, counts, K, D);
        it++;
        if (tol > 0 && shift < tol) break;
    }
    double elapsed = now_sec() - t0;

    printf("kmeans_seq: N=%lld D=%d K=%d iters=%d inertia=%.10e time=%.4f s\n",
           (long long)N, D, K, it, inertia, elapsed);
    /* Machine-readable line for run_benchmarks.sh:
       RESULT,mode,P,T,N,D,K,iters,time,comp,comm,inertia */
    printf("RESULT,seq,1,1,%lld,%d,%d,%d,%.6f,%.6f,%.6f,%.10e\n",
           (long long)N, D, K, it, elapsed, elapsed, 0.0, inertia);

    if (out) save_centroids(out, C, K, D, inertia);
    free(X); free(C); free(sums); free(counts);
    return 0;
}
