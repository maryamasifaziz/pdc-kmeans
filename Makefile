CC      = gcc
MPICC   = mpicc
CFLAGS  = -O3 -march=native -Wall -Wextra

all: gen_data kmeans_seq kmeans_hybrid

gen_data: gen_data.c common.h
	$(CC) $(CFLAGS) -o $@ gen_data.c -lm

kmeans_seq: kmeans_seq.c common.h
	$(CC) $(CFLAGS) -o $@ kmeans_seq.c -lm

kmeans_hybrid: kmeans_hybrid.c common.h
	$(MPICC) $(CFLAGS) -fopenmp -o $@ kmeans_hybrid.c -lm

# Scheduling experiment only: same program, loop schedule picked by OMP_SCHEDULE
# (e.g. OMP_SCHEDULE=dynamic,10000). Not used for the main results.
kmeans_hybrid_sched: kmeans_hybrid.c common.h
	$(MPICC) $(CFLAGS) -fopenmp -DRUNTIME_SCHEDULE -o $@ kmeans_hybrid.c -lm

clean:
	rm -f gen_data kmeans_seq kmeans_hybrid kmeans_hybrid_sched

.PHONY: all clean
