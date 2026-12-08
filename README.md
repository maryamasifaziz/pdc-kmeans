# Parallel K-Means Clustering on a Large Dataset using MPI + OpenMP

**Course:** Parallel and Distributed Computing (PDC), Semester Project #9
**Group:** Maryam Asif (23K-0505), Maheen Sodha (23K-0822)

We cluster 5 million 32-dimensional points (1.28 GB) into 64 clusters with a hybrid MPI + OpenMP
K-Means, and compare it with a sequential baseline. Every parallel run gives the same clustering
as the sequential one, and the best setup was **4.78× faster on 8 cores** (2 processes × 4 threads).

This README has two parts:

- [Part 1: Setup and reproducing the results](#part-1-setup-and-reproducing-the-results)
- [Part 2: Report](#part-2-report) (also as [`report.pdf`](report.pdf))

---

# Part 1: Setup and reproducing the results

## Repository layout

| Path | What it is |
|---|---|
| `common.h` | Shared helpers: dataset file format, reading a range of points, initial centroids, squared distance, centroid update, saving centroids |
| `gen_data.c` | Generates the synthetic dataset (Gaussian blobs in [0, 100]<sup>D</sup>, σ = 3, fixed seed) |
| `kmeans_seq.c` | Sequential K-Means, the baseline for all speedups |
| `kmeans_hybrid.c` | Parallel K-Means: MPI splits points across processes, OpenMP splits each process's points across threads |
| `compare.py` | Compares two centroid files, prints PASS or FAIL |
| `run_benchmarks.sh` | Times every processes × threads combination (powers of two, P × T ≤ physical cores) and appends to `results.csv` |
| `plot.py` | Turns `results.csv` into the graphs and `graphs/summary.csv` |
| `Makefile` | Builds everything |
| `results.csv` | Every timed run from our experiments |
| `day2_correctness.txt` | Full-dataset correctness check (sequential vs 1×4, 2×2, 4×1) |
| `graphs/` | All graphs and `summary.csv` (fastest run per setup, with speedup, efficiency, communication share) |
| `logs/` | Terminal output of each benchmark sweep, plus the two extra tests (`schedule_test.csv`, `six_worker_test.csv`) |
| `report.pdf` | The report (same content as Part 2 below) |

## Requirements

- Linux (we used Ubuntu 26.04 under WSL2 on Windows 11). Any recent Linux works.
- gcc with OpenMP, Open MPI, Python 3 with matplotlib.
- About 1.5 GB of free disk space and 2 GB of free RAM for the full 5M-point dataset.

```bash
sudo apt update
sudo apt install -y build-essential openmpi-bin libopenmpi-dev python3-matplotlib
```

On Windows, install WSL first (`wsl --install` in an administrator PowerShell, then restart), and
clone the repository inside the Linux home folder (`~`), not under `/mnt/c`, which is much slower.

## Build

```bash
git clone https://github.com/maryamasifaziz/pdc-kmeans.git
cd pdc-kmeans
make
```

This builds `gen_data`, `kmeans_seq` and `kmeans_hybrid` with `-O3 -march=native -Wall -Wextra`
(`-fopenmp` for the hybrid program).

## Quick test (under a minute)

```bash
./gen_data 200000 32 64 small.bin
./kmeans_seq small.bin 64 50 1e-4 c_seq.txt
OMP_NUM_THREADS=2 mpirun --bind-to none -np 2 ./kmeans_hybrid small.bin 64 50 1e-4 c_par.txt
python3 compare.py c_seq.txt c_par.txt        # prints PASS
```

> **Always pass `--bind-to none` to `mpirun`.** By default Open MPI pins each process to one core,
> so all of that process's OpenMP threads would share a single core and hybrid runs would be very slow.

## Program usage

```
./gen_data <N> <D> <true_k> <output.bin> [seed]     # seed defaults to 42
./kmeans_seq <data.bin> <K> <max_iters> [tol] [centroids_out.txt]
OMP_NUM_THREADS=<T> mpirun --bind-to none -np <P> ./kmeans_hybrid <data.bin> <K> <max_iters> [tol] [centroids_out.txt]
```

`tol = 0` disables the convergence check, so every run does exactly `max_iters` iterations (used for
all timing runs). Both K-Means programs print a readable line and a machine-readable line:

```
RESULT,mode,P,T,N,D,K,iters,time,comp,comm,inertia
```

`time` is the slowest process's wall time for the iterations (file reading is excluded), `comm` is
the longest time any process spent inside `MPI_Allreduce` (including waiting for slower processes),
and `comp = time - comm`.

## Reproducing every result in the report

The datasets are not in the repository. `gen_data` uses a fixed seed, so these commands recreate
exactly the files we used:

```bash
./gen_data 5000000 32 64 data.bin          # 1.28 GB, main dataset
./gen_data 2500000 32 64 data_2_5M.bin     # 0.64 GB
./gen_data 1000000 32 64 data_1M.bin       # 0.26 GB
```

**Correctness (report section 5).** Sequential vs three parallel setups on the full dataset:

```bash
./kmeans_seq data.bin 64 50 1e-4 c_seq.txt
for PT in "1 4" "2 2" "4 1"; do
  set -- $PT
  OMP_NUM_THREADS=$2 mpirun --bind-to none -np $1 ./kmeans_hybrid data.bin 64 50 1e-4 c_par_$1x$2.txt
  python3 compare.py c_seq.txt c_par_$1x$2.txt
done
```

**Benchmarks (report section 7).** Each sweep runs the sequential program and every P × T
combination three times and appends to `results.csv`. Arguments: data file, K, iterations, and
optionally the number of physical cores (default: read from `lscpu`; we used 8).

```bash
./run_benchmarks.sh data.bin 64 20 8          # main result, N = 5M, K = 64
./run_benchmarks.sh data.bin 16 20 8          # effect of K
./run_benchmarks.sh data.bin 128 20 8
./run_benchmarks.sh data_2_5M.bin 64 20 8     # effect of N
./run_benchmarks.sh data_1M.bin 64 20 8
python3 plot.py results.csv graphs            # graphs + graphs/summary.csv
```

The full set takes about an hour. Close other programs and keep the laptop plugged in while it runs.

**Extra test: OpenMP scheduling (report section 7.5).**

```bash
make kmeans_hybrid_sched                       # same program, schedule chosen by OMP_SCHEDULE
for S in static "dynamic,10000" guided; do
  OMP_SCHEDULE=$S OMP_NUM_THREADS=8 mpirun --bind-to none -x OMP_SCHEDULE -x OMP_NUM_THREADS -np 1 ./kmeans_hybrid_sched data.bin 64 20 0
  OMP_SCHEDULE=$S OMP_NUM_THREADS=4 mpirun --bind-to none -x OMP_SCHEDULE -x OMP_NUM_THREADS -np 2 ./kmeans_hybrid_sched data.bin 64 20 0
done
```

**Extra test: six workers (report section 7.6).** The same command as above with `kmeans_hybrid`
for P × T = 1×6, 2×3, 3×2, 6×1 (plus 4 and 8 workers in the same session for comparison).

Your times will differ from ours on other hardware, and by up to about 10% between sessions on the
same laptop. Speedups and the PASS results should match closely.

---

# Part 2: Report

## Abstract

We parallelised K-Means clustering of 5 million 32-dimensional points into 64 clusters with a
hybrid MPI + OpenMP design. MPI splits the points into contiguous blocks, one per process; each
process reads only its own block, and the processes combine their partial centroid sums with
`MPI_Allreduce` once per iteration, about 17 KB regardless of the dataset size. Inside each process,
OpenMP threads accumulate into private arrays to avoid race conditions. All parallel runs match the
sequential result to a relative difference of 2.3 × 10<sup>-14</sup>. On an Intel Core i7-1370P laptop, the
best setup (2 processes × 4 threads) reached a 4.78× speedup on 8 cores, and runs up to 4 cores
were close to linear (efficiency 0.88). Communication stayed below 9% of the run time at 5M points.
Further tests indicate that the laptop's mix of fast and slow cores, together with lower clock speeds
under load, limits scaling beyond 6 cores.

## 1. Problem

Clustering groups similar data points together without labels, and K-Means is one of the most
widely used clustering algorithms. Its cost grows with the number of points N, the number of
clusters K and the number of dimensions D, so large datasets take a long time on one core.

As stated in our proposal, we cluster **5,000,000 points with 32 dimensions each (1.28 GB) into
K = 64 clusters**. One iteration needs about 320 million point-to-centroid distance calculations,
roughly 10 billion per-dimension operations, and the sequential program takes 3.3 s per iteration.
Because every point can be assigned to its nearest centroid independently, the problem is a good
fit for parallel computing.

We implement a sequential baseline and a hybrid parallel version that uses MPI between processes
and OpenMP threads inside each process. We check that both give the same result, then measure
speedup and efficiency for pure MPI, pure OpenMP and hybrid configurations, for three values of K
and three dataset sizes.

## 2. K-Means algorithm

Given N points and K initial centroids, K-Means repeats two steps:

1. **Assignment:** each point is assigned to the centroid with the smallest squared Euclidean distance.
2. **Update:** each centroid moves to the mean of the points assigned to it.

The loop stops when the largest centroid movement falls below a tolerance, or after a maximum number
of iterations. For timing runs the tolerance is 0, so every run does exactly the same number of
iterations. Squared distances are used without `sqrt`, since the nearest centroid is the same either
way. **Inertia** (the sum of squared distances from each point to its centroid) measures the result.

**Complexity.** The assignment step costs O(N·K·D) per iteration and the update step O(N·D + K·D).
With N = 5,000,000, K = 64 and D = 32, the assignment step dominates. Each point's assignment is
independent of every other point's, which is what we parallelise.

## 3. Dataset

`gen_data.c` generates the data synthetically: it places 64 true cluster centres uniformly at random
in [0, 100]<sup>32</sup>, then draws each point around a randomly chosen centre with Gaussian noise
(σ = 3). A fixed seed (42) and its own random number generator (splitmix64) make the file identical
on every machine.

| Dataset | Points N | Dimensions D | File size |
|---|---|---|---|
| Main | 5,000,000 | 32 | 1.28 GB |
| Medium | 2,500,000 | 32 | 0.64 GB |
| Small | 1,000,000 | 32 | 0.26 GB |

**File format.** An 8-byte integer N, a 4-byte integer D, then N × D doubles stored point by point.
Every point has the same size, so a process can seek directly to point *i* at byte offset
12 + 8·*i*·D.

**Initial centroids.** Centroid *c* starts at point number *c*·⌊N / K⌋. The rule is deterministic,
so the sequential and parallel runs start from the same centroids and can be compared exactly.

## 4. Parallel design

### 4.1 MPI: distributing points across processes

- **Data decomposition.** The N points are split into P contiguous blocks. Each process gets
  ⌊N / P⌋ points and the first N mod P processes get one extra. Each process reads only its own block
  from the file with `fseeko`, so no process holds the full 1.28 GB and no point data is ever sent.
- **Initial centroids.** Rank 0 reads the K starting centroids and sends them to all ranks with `MPI_Bcast`.
- **Per-iteration communication.** After the assignment step each process holds partial sums
  (K × D doubles), partial counts (K integers) and a partial inertia. Three `MPI_Allreduce` calls with
  `MPI_SUM` give every process the global totals. Every process then computes the same new centroids
  and the same convergence decision, so no further broadcast is needed.
- **Communication volume.** For K = 64 and D = 32: 64 × 32 × 8 + 64 × 8 + 8 ≈ 17 KB per iteration,
  independent of N.

```
 data.bin (5M points)
 ├── rank 0: points 0 … 1.25M      ── thread 0 | thread 1
 ├── rank 1: points 1.25M … 2.5M   ── thread 0 | thread 1
 ├── rank 2: points 2.5M … 3.75M   ── thread 0 | thread 1
 └── rank 3: points 3.75M … 5M     ── thread 0 | thread 1
         each iteration: MPI_Allreduce of sums, counts, inertia (~17 KB)
```
*Figure 1: data decomposition with 4 processes × 2 threads.*

### 4.2 OpenMP: threads within a process

Inside each process, the assignment loop is shared among threads with `#pragma omp for schedule(static)`.
Every point costs the same work, so static scheduling gives balanced chunks with the least overhead.

**Avoiding the race condition.** If threads updated shared sums and counts directly, two threads
assigning points to the same centroid could overwrite each other's updates. Each thread therefore
keeps private arrays (K × D sums and K counts, 16 KB for K = 64) and adds them into the process's
arrays once per iteration inside a `#pragma omp critical` section. Inertia is combined with
`reduction(+:local_inertia)`. We did not use `#pragma omp atomic` on each update: that would be 33
atomic operations per point (32 sums and a count), about 165 million per iteration at N = 5M, with
heavy contention on shared cache lines.

### 4.3 Hybrid execution

MPI is started with `MPI_Init_thread` at level `MPI_THREAD_FUNNELED`, because only the main thread
calls MPI, always outside OpenMP parallel regions. One iteration:

1. Each process resets its partial sums and counts.
2. OpenMP threads assign the process's points and accumulate private sums and counts.
3. Threads merge their private arrays in a critical section.
4. Processes combine partial results with `MPI_Allreduce`.
5. Every process computes the new centroids and checks convergence.

The same program runs as pure MPI (`OMP_NUM_THREADS=1`), pure OpenMP (one process) or hybrid.

## 5. Correctness

We ran the sequential and parallel versions on the full dataset with the same initial centroids,
K = 64, 50 iterations and tolerance 10<sup>-4</sup>, then compared the final centroids with `compare.py`
(full output in [`day2_correctness.txt`](day2_correctness.txt)).

| Configuration (P × T) | Iterations | Final inertia | Max relative centroid difference | Result |
|---|---|---|---|---|
| Sequential | 50 | 2.0054012419 × 10<sup>10</sup> | reference | reference |
| 1 × 4 | 50 | 2.0054012419 × 10<sup>10</sup> | 2.3 × 10<sup>-14</sup> | PASS |
| 2 × 2 | 50 | 2.0054012419 × 10<sup>10</sup> | 2.3 × 10<sup>-14</sup> | PASS |
| 4 × 1 | 50 | 2.0054012419 × 10<sup>10</sup> | 2.3 × 10<sup>-14</sup> | PASS |

The largest absolute centroid difference was 2.3 × 10<sup>-12</sup> and the inertia differed by
5.3 × 10<sup>-14</sup> relative. These tiny differences are expected: floating-point addition is not
associative, and the parallel version adds partial sums in a different order (per thread, per
process, then across processes). A race condition or partitioning bug would instead give differences
of 10<sup>-3</sup> or more and a different inertia.

## 6. Experimental setup

| Item | Value |
|---|---|
| CPU | Intel Core i7-1370P: 14 cores (6 performance cores with hyper-threading + 8 efficiency cores), 20 hardware threads |
| Visible to Linux | WSL2 reports 10 cores × 2 threads; we used at most 8 workers so cores were never oversubscribed |
| RAM | 16 GB (7.6 GB visible to WSL2) |
| Operating system | Windows 11 + WSL2, Ubuntu 26.04 LTS |
| Compiler | gcc 15.2.0, `-O3 -march=native`, `-fopenmp` for the parallel build |
| MPI library | Open MPI 5.0.10, ranks started with `mpirun --bind-to none` |
| Iterations per timed run | 20, tolerance 0 (fixed iteration count) |
| Repeats | 3 per configuration; the fastest run is reported |

**Timing.** Time is measured with `MPI_Wtime` (sequential: `clock_gettime`) from after the data is
loaded to the end of the last iteration. The parallel time is the maximum over all processes.
Communication time is the time spent inside `MPI_Allreduce`, which includes waiting for slower
processes. All runs were done on one laptop, plugged in, with other applications closed.

## 7. Results

### 7.1 Sequential baseline

The sequential version took 170.5 s for 50 iterations on the full dataset (N = 5M, K = 64), and
65.76 s for the 20-iteration timing runs, about 3.3 s per iteration.

### 7.2 Speedup and efficiency (N = 5M, K = 64)

![Speedup and efficiency](graphs/speedup_efficiency_N5000000_K64.png)
*Figure 2: speedup and efficiency against cores for pure MPI, pure OpenMP and the best hybrid split.*

| P × T | Mode | Time (s) | Comm (s) | Speedup | Efficiency |
|---|---|---|---|---|---|
| 1 × 1 | parallel code, 1 core | 61.03 | 0.00 | 1.08 | 1.08 |
| 1 × 2 | OpenMP | 32.29 | 0.00 | 2.04 | 1.02 |
| 2 × 1 | MPI | 32.84 | 0.60 | 2.00 | 1.00 |
| 1 × 4 | OpenMP | 18.69 | 0.00 | 3.52 | 0.88 |
| 2 × 2 | Hybrid | 18.78 | 0.07 | 3.50 | 0.88 |
| 4 × 1 | MPI | 19.04 | 0.37 | 3.45 | 0.86 |
| 1 × 8 | OpenMP | 14.69 | 0.00 | 4.48 | 0.56 |
| 2 × 4 | Hybrid | **13.75** | 0.24 | **4.78** | **0.60** |
| 4 × 2 | Hybrid | 14.27 | 0.68 | 4.61 | 0.58 |
| 8 × 1 | MPI | 14.50 | 1.27 | 4.53 | 0.57 |

Speedup = T_seq / T_parallel with T_seq = 65.76 s; efficiency = speedup / cores. Scaling was close to
linear up to 4 cores. The 1 × 1 run was 7% faster than the sequential program; run-to-run variation
on this laptop is of that size (at K = 16 the 1 × 1 run was 1% slower), so speedups above 1 per
core at 2 cores should not be read as super-linear scaling.

### 7.3 Time breakdown and effect of K

![Time breakdown](graphs/time_breakdown_N5000000_K64.png)
*Figure 3: compute and communication time for every processes × threads setup (N = 5M, K = 64).*

| K | T_seq (s) | Best P × T | Best time (s) | Speedup | Efficiency | Comm share |
|---|---|---|---|---|---|---|
| 16 | 17.09 | 1 × 8 | 4.11 | 4.16 | 0.52 | 0.0% |
| 64 | 65.76 | 2 × 4 | 13.75 | 4.78 | 0.60 | 1.8% |
| 128 | 114.03 | 8 × 1 | 24.80 | 4.60 | 0.57 | 8.5% |

K = 16 scaled worst: each iteration does a quarter of the K = 64 work (about 0.2 s on 8 cores), so
fixed costs such as starting the thread team and the merge take a larger share. K = 64 and K = 128
scaled similarly.

![Effect of K](graphs/effect_of_K_N5000000.png)
*Figure 4: efficiency of the fastest split against cores for K = 16, 64 and 128.*

### 7.4 Effect of dataset size N (K = 64)

| N | T_seq (s) | Best P × T | Best time (s) | Speedup | Efficiency | Comm share of 8 × 1 |
|---|---|---|---|---|---|---|
| 1,000,000 | 12.85 | 1 × 8 | 3.09 | 4.15 | 0.52 | 23.9% |
| 2,500,000 | 30.28 | 1 × 8 | 6.72 | 4.50 | 0.56 | 13.0% |
| 5,000,000 | 65.76 | 2 × 4 | 13.75 | 4.78 | 0.60 | 8.8% |

Speedup and efficiency rise with N, and the communication share of pure MPI (8 × 1) falls from 23.9%
to 8.8%: the message stays at 17 KB per iteration while the computation grows with N.

![Effect of N](graphs/effect_of_N_K64.png)
*Figure 5: efficiency of the fastest split against cores for N = 1M, 2.5M and 5M.*

### 7.5 Scheduling test

To test whether uneven core speeds limit efficiency, we built a version whose OpenMP schedule is
chosen at run time (`make kmeans_hybrid_sched`, `OMP_SCHEDULE`). Each schedule ran three times at
N = 5M, K = 64, 20 iterations, with the repeats interleaved so heat affected all schedules alike; the
fastest run is shown ([`logs/schedule_test.csv`](logs/schedule_test.csv)).

| Setup | static (s) | dynamic,10000 (s) | guided (s) |
|---|---|---|---|
| 1 × 8 | 12.78 | **12.15** | 12.88 |
| 2 × 4 | 13.74 | **13.01** | 13.29 |

Dynamic scheduling was about 5% faster than static at 8 cores and won all six paired runs; guided
gave no consistent gain. Dynamic lets threads on fast cores take extra chunks instead of waiting. It
cannot help MPI processes, whose point ranges are fixed.

### 7.6 Six workers

The i7-1370P has 6 performance cores, so up to 6 workers can all run on fast cores. We ran the
sequential version and 4, 6 and 8 workers in one session (N = 5M, K = 64, 20 iterations, three
interleaved repeats, fastest shown; T_seq = 64.97 s in this session;
[`logs/six_worker_test.csv`](logs/six_worker_test.csv)).

| P × T | Cores | Time (s) | Speedup | Efficiency | Comm + waiting (s) |
|---|---|---|---|---|---|
| 1 × 4 | 4 | 18.61 | 3.49 | 0.87 | 0.00 |
| 4 × 1 | 4 | 19.61 | 3.31 | 0.83 | 0.28 |
| 1 × 6 | 6 | 14.13 | 4.60 | 0.77 | 0.00 |
| 3 × 2 | 6 | 14.87 | 4.37 | 0.73 | 0.29 |
| 2 × 3 | 6 | 14.95 | 4.35 | 0.72 | 0.08 |
| 6 × 1 | 6 | 14.98 | 4.34 | 0.72 | 0.29 |
| 1 × 8 | 8 | 13.62 | 4.77 | 0.60 | 0.00 |
| 2 × 4 | 8 | 14.24 | 4.56 | 0.57 | 0.41 |
| 8 × 1 | 8 | 15.11 | 4.30 | 0.54 | 2.24 |

- Going from 4 to 6 cores raised the best speedup by 1.11 (3.49× to 4.60×); going from 6 to 8 raised
  it by only 0.17 (to 4.77×).
- Pure MPI waiting stayed flat from 4 to 6 processes (0.28 s, 0.29 s) but rose to 2.24 s at 8, although
  every process sends the same 17 KB. This fits two of the 8 processes running on slower cores while
  the other six wait for them in `MPI_Allreduce`.
- Efficiency already fell from 0.87 to 0.77 between 4 and 6 cores, which fits the turbo clock dropping
  as more cores get busy.

WSL does not show which physical core each thread runs on, so the link to performance and efficiency
cores is inferred from timings, not observed directly. All runs gave the same inertia as the main sweep.

## 8. Discussion

- **Scalability.** Speedup reached 4.78× on 8 cores and was close to linear up to 4 cores (3.5×,
  efficiency 0.88). K-Means is compute-bound here: each 256-byte point needs about 6,000
  floating-point operations against 64 centroids, so extra cores help a lot.
- **Why efficiency drops below 1.** Communication cannot explain the drop: pure OpenMP, which makes
  no MPI calls, fell just as far (efficiency 0.56 at 8 threads). The causes are mainly in the hardware:
  lower turbo clock speed under load and heat as more cores are busy; uneven core speeds (performance
  vs efficiency cores); processes waiting in `MPI_Allreduce` for the slowest one; and the small serial
  parts (centroid update, critical merge), as Amdahl's law predicts. Memory bandwidth is not the limit:
  even at K = 16 on 8 cores we stream about 6 GB/s, well below what the laptop's memory delivers.
- **Performance and efficiency cores.** `schedule(static)` and the even MPI split give every worker
  the same number of points, so a worker on an efficiency core finishes last and the others wait for
  it. The data fits this: workers 5 and 6 added 1.11× of speedup but workers 7 and 8 only 0.17×, and
  pure MPI waiting jumped from 0.29 s at 6 processes to 2.24 s at 8 (section 7.6). Dynamic scheduling
  recovered at least 5% (section 7.5): a real but small part of the drop.
- **Communication cost.** The message is about 17 KB per iteration regardless of N, so communication
  stays small: at most 8.8% of the run time at 5M points. Most measured communication time is waiting
  for slower processes, not data transfer.
- **Pure MPI vs pure OpenMP vs hybrid.** At 2 and 4 cores the three were within 2% of each other. At
  8 cores hybrid 2 × 4 was fastest in the main sweep, 5% ahead of pure MPI and 7% ahead of pure OpenMP,
  but in a later session pure OpenMP was fastest. The same 1 × 8 run took 14.69 s in one session and
  12.78 s in another, a gap larger than the differences between setups, so we do not declare a single
  winner on this machine. On one machine MPI messages travel through shared memory, so the approaches
  are close; on a multi-node cluster hybrid would usually win, because fewer processes join the
  Allreduce and threads share memory within a node.
- **Effect of K.** Computation grows as N·K·D while communication grows only as K·D. K = 64 and K = 128
  scaled alike (4.78× and 4.60×); K = 16 scaled worst (4.16×) because its iterations are short and
  fixed per-iteration costs weigh more.
- **Effect of N.** With less work per process and the same 17 KB per iteration, smaller datasets
  scaled worse (4.15× at 1M vs 4.78× at 5M) and spent a larger share of time communicating.
- **Clustering quality.** The final inertia is about 14 times the ideal (N·D·σ² ≈ 1.44 × 10<sup>9</sup>),
  because the deterministic starting rule leaves some true clusters without a starting centroid. This
  affects the quality of the clusters, not the speedup: every iteration does the same work either way.
  K-Means++ initialisation would fix it.

## 9. Conclusion

We implemented K-Means clustering of 5 million 32-dimensional points with a hybrid MPI + OpenMP
design and a sequential baseline. The parallel version produces the same clustering as the sequential
one (relative difference 2.3 × 10<sup>-14</sup>) and reached a 4.78× speedup on 8 cores (2 processes × 4
threads). Because only about 17 KB is exchanged per iteration, communication stayed small, and
efficiency rose with both K and N. The main limits came from the laptop itself: lower clock speeds
as more cores are busy, and a mix of fast and slow cores that leaves some workers waiting, which is
why scaling flattens beyond 6 cores.

**Possible improvements:** K-Means++ initialisation for better clusters; dynamic OpenMP scheduling
or uneven MPI splits on hybrid-core CPUs; explicit SIMD vectorisation of the distance loop;
overlapping communication with computation using non-blocking `MPI_Iallreduce`; and running on a
multi-node cluster to test hybrid scaling across machines.

## References

1. S. P. Lloyd, "Least squares quantization in PCM," *IEEE Transactions on Information Theory*, vol. 28, no. 2, pp. 129–137, 1982.
2. D. Arthur and S. Vassilvitskii, "k-means++: The advantages of careful seeding," in *Proc. 18th ACM-SIAM Symposium on Discrete Algorithms (SODA)*, 2007.
3. G. M. Amdahl, "Validity of the single processor approach to achieving large scale computing capabilities," in *Proc. AFIPS Spring Joint Computer Conference*, 1967.
4. Message Passing Interface Forum, *MPI: A Message-Passing Interface Standard, Version 4.0*, 2021.
5. OpenMP Architecture Review Board, *OpenMP Application Programming Interface, Version 5.2*, 2021.
