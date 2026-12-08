#!/usr/bin/env bash
# run_benchmarks.sh - time kmeans_seq and every processes x threads combination.
#
# Usage: ./run_benchmarks.sh <data.bin> [K] [iters] [physical cores]
#   K defaults to 64, iters to 20, physical cores to what lscpu reports.
# Environment:
#   REPEATS=3                       runs per setup (plot.py keeps the fastest)
#   OUT=results.csv                 where results are appended
#   MPIRUN_FLAGS="--bind-to none"   extra mpirun flags. --bind-to none matters: by default
#                                   OpenMPI pins each rank to one core, so its OpenMP
#                                   threads would all share that core.
#
# Uses powers of two with processes x threads <= physical cores, tol = 0 so
# every run does exactly <iters> iterations.
set -euo pipefail

DATA=${1:?usage: ./run_benchmarks.sh <data.bin> [K] [iters] [physical cores]}
K=${2:-64}
ITERS=${3:-20}
if [[ -n "${4:-}" ]]; then
    CORES=$4
else
    per_socket=$(lscpu | awk -F: '/^Core\(s\) per socket/ {gsub(/ /, "", $2); print $2}')
    sockets=$(lscpu | awk -F: '/^Socket\(s\)/ {gsub(/ /, "", $2); print $2}')
    CORES=$(( ${per_socket:-1} * ${sockets:-1} ))
fi
REPEATS=${REPEATS:-3}
OUT=${OUT:-results.csv}
MPIRUN_FLAGS=${MPIRUN_FLAGS:---bind-to none}
DIR=$(cd "$(dirname "$0")" && pwd)

[[ -f "$DATA" ]] || { echo "error: $DATA not found" >&2; exit 1; }
[[ -f "$OUT" ]] || echo "mode,P,T,N,D,K,iters,time,comp,comm,inertia,run" > "$OUT"

echo "data=$DATA K=$K iters=$ITERS physical cores=$CORES repeats=$REPEATS -> $OUT"

run_one() { # run_one <label> <command...>
    local label=$1; shift
    local output line
    if ! output=$("$@" 2>&1); then
        echo "FAILED: $label"; echo "$output"; exit 1
    fi
    line=$(grep '^RESULT,' <<< "$output" | tail -n 1)
    echo "${line#RESULT,},$r" >> "$OUT"
    printf '  %-14s run %d: %8.3f s\n' "$label" "$r" "$(cut -d, -f8 <<< "${line#RESULT,}")"
}

for r in $(seq 1 "$REPEATS"); do
    run_one "seq" "$DIR/kmeans_seq" "$DATA" "$K" "$ITERS" 0
done

for P in 1 2 4 8 16 32 64; do
    for T in 1 2 4 8 16 32 64; do
        (( P * T <= CORES )) || continue
        export OMP_NUM_THREADS=$T
        for r in $(seq 1 "$REPEATS"); do
            # shellcheck disable=SC2086
            run_one "P=$P T=$T" \
                mpirun $MPIRUN_FLAGS -np "$P" -x OMP_NUM_THREADS "$DIR/kmeans_hybrid" "$DATA" "$K" "$ITERS" 0
        done
    done
done
echo "done. Next: python3 plot.py $OUT graphs"
