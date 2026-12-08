#!/usr/bin/env python3
"""Compare two centroid files (from kmeans_seq / kmeans_hybrid) and print PASS or FAIL.

Usage: python3 compare.py c_seq.txt c_par.txt [tolerance]

Differences around 1e-12 are floating-point rounding (the parallel code adds the
points in a different order). A real bug, like a race condition, shows up as
differences of 1e-3 or more and a different inertia.
"""
import sys


def load(path):
    with open(path) as f:
        lines = [ln.split() for ln in f if ln.strip() and not ln.startswith("#")]
    k, d, inertia = int(lines[0][0]), int(lines[0][1]), float(lines[0][2])
    rows = [[float(v) for v in ln] for ln in lines[1:]]
    if len(rows) != k or any(len(r) != d for r in rows):
        sys.exit(f"{path}: expected {k} rows of {d} numbers")
    return k, d, inertia, rows


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    tol = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-6
    k1, d1, in1, a = load(sys.argv[1])
    k2, d2, in2, b = load(sys.argv[2])
    if (k1, d1) != (k2, d2):
        print(f"FAIL: shapes differ ({k1}x{d1} vs {k2}x{d2})")
        sys.exit(1)

    max_abs = max(abs(x - y) for ra, rb in zip(a, b) for x, y in zip(ra, rb))
    scale = max(abs(x) for r in a for x in r) or 1.0
    max_rel = max_abs / scale
    inertia_rel = abs(in1 - in2) / max(abs(in1), 1e-300)

    print(f"K={k1} D={d1}")
    print(f"max |centroid difference|     = {max_abs:.3e}  (relative {max_rel:.3e})")
    print(f"inertia: {in1:.10e} vs {in2:.10e}  (relative difference {inertia_rel:.3e})")
    ok = max_rel < tol and inertia_rel < tol
    print("PASS" if ok else f"FAIL (tolerance {tol:g})")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
