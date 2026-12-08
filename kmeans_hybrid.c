/*
 * kmeans_hybrid.c - parallel K-Means with MPI + OpenMP.
 *
 * Usage: mpirun -np <P> ./kmeans_hybrid <data.bin> <K> <max_iters> [tol] [centroids_out.txt]
 *   with OMP_NUM_THREADS=<T> in the environment.
 *
 * MPI part (between processes):
 *   - the N points are split into P nearly equal chunks; each rank reads only its own chunk
 *   - rank 0 picks the initial centroids and broadcasts them
 *   - every iteration, MPI_Allreduce adds up the per-rank sums and counts
 * OpenMP part (inside one process):
 *   - the rank's points are split between T threads (schedule(static))
 *   - every thread accumulates into private sums/counts, merged once in a critical section
 * Only the main thread calls MPI (MPI_THREAD_FUNNELED).
 */
#include <mpi.h>
#include <omp.h>

#include "common.h"

int main(int argc, char **argv)
{
    int provided, rank, nprocs;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);

    if (argc < 4) {
        if (rank == 0)
            fprintf(stderr, "usage: %s <data.bin> <K> <max_iters> [tol] [centroids_out.txt]\n", argv[0]);
        MPI_Finalize();
        return 1;
    }
    if (provided < MPI_THREAD_FUNNELED && rank == 0)
        fprintf(stderr, "warning: MPI library does not support MPI_THREAD_FUNNELED\n");

    const char *path = argv[1];
    int K = atoi(argv[2]);
    int max_iters = atoi(argv[3]);
    double tol = argc > 4 ? atof(argv[4]) : 1e-4;
    const char *out = argc > 5 ? argv[5] : NULL;

    int64_t N;
    int32_t D;
    read_header(path, &N, &D);
    if (K <= 0 || (int64_t)K > N) {
        if (rank == 0) fprintf(stderr, "error: K must be between 1 and N\n");
        MPI_Finalize();
        return 1;
    }

    /* 1. Split N points over P ranks: the first (N % P) ranks get one extra point. */
    int64_t base = N / nprocs, rem = N % nprocs;
    int64_t my_n = base + (rank < rem ? 1 : 0);
    int64_t my_start = rank * base + (rank < rem ? rank : rem);

    /* 2. Each rank reads only its own chunk (1.28 GB / P of memory each). */
    double *X = xmalloc((size_t)my_n * D * sizeof(double));
    read_points(path, my_start, my_n, D, X);

    /* 3. Rank 0 picks the starting centroids and broadcasts them. */
    double *C = xmalloc((size_t)K * D * sizeof(double));
    if (rank == 0) init_centroids(path, N, D, K, C);
    MPI_Bcast(C, K * D, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    double *local_sums = xmalloc((size_t)K * D * sizeof(double));
    double *global_sums = xmalloc((size_t)K * D * sizeof(double));
    int64_t *local_counts = xmalloc((size_t)K * sizeof(int64_t));
    int64_t *global_counts = xmalloc((size_t)K * sizeof(int64_t));

    /* 5. Timing: file reading is done; everyone starts the clock together. */
    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();
    double comm_time = 0.0;
    double inertia = 0.0;
    int it = 0;

    while (it < max_iters) {
        memset(local_sums, 0, (size_t)K * D * sizeof(double));
        memset(local_counts, 0, (size_t)K * sizeof(int64_t));
        double local_inertia = 0.0;

        /* OpenMP: threads share X and C; each has private t_sums/t_counts (no race). */
        #pragma omp parallel reduction(+:local_inertia)
        {
            double *t_sums = xcalloc((size_t)K * D, sizeof(double));
            int64_t *t_counts = xcalloc((size_t)K, sizeof(int64_t));

#ifdef RUNTIME_SCHEDULE
            /* test build only (make kmeans_hybrid_sched): schedule chosen by OMP_SCHEDULE */
            #pragma omp for schedule(runtime)
#else
            #pragma omp for schedule(static)
#endif
            for (int64_t i = 0; i < my_n; i++) {
                const double *x = X + (size_t)i * D;
                double bestd;
                int best = nearest(x, C, K, D, &bestd);
                local_inertia += bestd;
                t_counts[best]++;
                for (int j = 0; j < D; j++) t_sums[(size_t)best * D + j] += x[j];
            }

            #pragma omp critical /* one thread at a time merges into the rank's totals */
            {
                for (size_t k = 0; k < (size_t)K * D; k++) local_sums[k] += t_sums[k];
                for (int c = 0; c < K; c++) local_counts[c] += t_counts[c];
            }
            free(t_sums);
            free(t_counts);
        }

        /* 4. Combine across ranks: every rank gets the global sums and counts (~17 KB for K=64). */
        double tc = MPI_Wtime();
        MPI_Allreduce(local_sums, global_sums, K * D, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(local_counts, global_counts, K, MPI_INT64_T, MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(&local_inertia, &inertia, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        comm_time += MPI_Wtime() - tc;

        /* Every rank computes the same new centroids and the same convergence decision. */
        double shift = update_centroids(C, global_sums, global_counts, K, D);
        it++;
        if (tol > 0 && shift < tol) break;
    }

    double elapsed = MPI_Wtime() - t0;
    double max_elapsed, max_comm;
    MPI_Reduce(&elapsed, &max_elapsed, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&comm_time, &max_comm, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        int T = omp_get_max_threads();
        /* comm = the longest time any rank spent inside MPI_Allreduce. It includes
           waiting for slower ranks to arrive, not only sending data. */
        double comm = max_comm;
        double max_compute = max_elapsed - comm;
        printf("kmeans_hybrid: P=%d T=%d N=%lld D=%d K=%d iters=%d inertia=%.10e "
               "time=%.4f s (compute %.4f s, comm %.4f s)\n",
               nprocs, T, (long long)N, D, K, it, inertia, max_elapsed, max_compute, comm);
        printf("RESULT,hybrid,%d,%d,%lld,%d,%d,%d,%.6f,%.6f,%.6f,%.10e\n",
               nprocs, T, (long long)N, D, K, it, max_elapsed, max_compute, comm, inertia);
        if (out) save_centroids(out, C, K, D, inertia);
    }

    free(X); free(C);
    free(local_sums); free(global_sums); free(local_counts); free(global_counts);
    MPI_Finalize();
    return 0;
}
