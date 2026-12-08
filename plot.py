#!/usr/bin/env python3
"""Turn results.csv into graphs and summary.csv.

Usage: python3 plot.py [results.csv] [output_dir]

For every (N, K) in the file it writes:
  speedup_efficiency_N<N>_K<K>.png  speedup and efficiency vs cores: pure MPI,
                                    pure OpenMP, best hybrid, ideal
  time_breakdown_N<N>_K<K>.png      compute vs communication time for every P x T
If several N (or K) were run, it also writes effect_of_N_K<K>.png / effect_of_K_N<N>.png.
Repeated runs of the same setup are reduced to the fastest one.
"""
import csv
import os
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

src = sys.argv[1] if len(sys.argv) > 1 else "results.csv"
outdir = sys.argv[2] if len(sys.argv) > 2 else "graphs"
os.makedirs(outdir, exist_ok=True)

# fastest run per (N, K, mode, P, T)
best = {}
with open(src) as f:
    for row in csv.DictReader(f):
        key = (int(row["N"]), int(row["K"]), row["mode"], int(row["P"]), int(row["T"]))
        rec = {
            "time": float(row["time"]),
            "comp": float(row["comp"]),
            "comm": float(row["comm"]),
            "D": int(row["D"]),
            "iters": int(row["iters"]),
        }
        if key not in best or rec["time"] < best[key]["time"]:
            best[key] = rec

groups = defaultdict(dict)  # (N, K) -> {(mode, P, T): rec}
for (n, k, mode, p, t), rec in best.items():
    groups[(n, k)][(mode, p, t)] = rec


def series(runs, t_seq):
    """Return {name: [(cores, speedup, efficiency, P, T)]} for the three modes."""
    hybrid = [(p, t, r) for (m, p, t), r in runs.items() if m == "hybrid"]
    out = {"Pure MPI (T=1)": [], "Pure OpenMP (P=1)": [], "Best hybrid (P>1, T>1)": []}
    by_cores = defaultdict(list)
    for p, t, r in hybrid:
        by_cores[p * t].append((p, t, r))
    for c in sorted(by_cores):
        for name, cond in (
            ("Pure MPI (T=1)", lambda p, t: t == 1),
            ("Pure OpenMP (P=1)", lambda p, t: p == 1),
            ("Best hybrid (P>1, T>1)", lambda p, t: p > 1 and t > 1),
        ):
            cand = [(p, t, r) for p, t, r in by_cores[c] if cond(p, t)]
            if cand:
                p, t, r = min(cand, key=lambda x: x[2]["time"])
                s = t_seq / r["time"]
                out[name].append((c, s, s / c, p, t))
    return out


summary = []
markers = {"Pure MPI (T=1)": "o", "Pure OpenMP (P=1)": "s", "Best hybrid (P>1, T>1)": "^"}
best_speedup = {}  # (N, K) -> [(cores, best speedup at that core count)]

for (n, k), runs in sorted(groups.items()):
    seq = runs.get(("seq", 1, 1))
    if not seq:
        print(f"skipping N={n} K={k}: no sequential run")
        continue
    t_seq = seq["time"]
    tag = f"N{n}_K{k}"
    title = f"N = {n:,}, K = {k}, D = {seq['D']}, {seq['iters']} iterations"
    lines = series(runs, t_seq)
    max_c = max((p * t for (m, p, t) in runs if m == "hybrid"), default=1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, (metric, idx, ylabel) in zip(axes, (
        ("speedup", 1, "Speedup  (T_seq / T_par)"),
        ("efficiency", 2, "Efficiency  (speedup / cores)"),
    )):
        for name, pts in lines.items():
            if pts:
                ax.plot([p[0] for p in pts], [p[idx] for p in pts], marker=markers[name], label=name)
        cs = sorted({p[0] for pts in lines.values() for p in pts})
        if cs:
            ax.plot(cs, cs if metric == "speedup" else [1] * len(cs), "k--", lw=1, label="Ideal")
        ax.set_xscale("log", base=2)
        ax.set_xticks(cs)
        ax.set_xticklabels([str(c) for c in cs])
        ax.set_xlabel("Cores used (P x T)")
        ax.set_ylabel(ylabel)
        if metric == "efficiency":
            ax.set_ylim(0, 1.15)
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, f"speedup_efficiency_{tag}.png"), dpi=150)
    plt.close(fig)

    configs = sorted(((p, t, r) for (m, p, t), r in runs.items() if m == "hybrid"),
                     key=lambda x: (x[0] * x[1], x[0]))
    fig, ax = plt.subplots(figsize=(max(6.5, 0.6 * len(configs) + 2), 4.5))
    labels = ["seq"] + [f"{p}x{t}" for p, t, _ in configs]
    comp = [seq["comp"]] + [r["comp"] for _, _, r in configs]
    comm = [seq["comm"]] + [r["comm"] for _, _, r in configs]
    ax.bar(labels, comp, label="Compute")
    ax.bar(labels, comm, bottom=comp, label="Communication + waiting")
    ax.set_xlabel("Processes x threads")
    ax.set_ylabel("Time (s)")
    ax.set_title(title, fontsize=10)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, f"time_breakdown_{tag}.png"), dpi=150)
    plt.close(fig)

    summary.append([n, k, "seq", 1, 1, 1, t_seq, seq["comp"], seq["comm"], 1.0, 1.0, 0.0])
    per_core_best = defaultdict(float)
    for p, t, r in configs:
        c = p * t
        s = t_seq / r["time"]
        per_core_best[c] = max(per_core_best[c], s)
        mode = "MPI" if t == 1 and p > 1 else "OpenMP" if p == 1 and t > 1 else "hybrid" if p > 1 else "1x1"
        summary.append([n, k, mode, p, t, c, r["time"], r["comp"], r["comm"],
                        s, s / c, 100.0 * r["comm"] / r["time"] if r["time"] else 0.0])
    best_speedup[(n, k)] = sorted(per_core_best.items())
    print(f"N={n} K={k}: T_seq={t_seq:.3f}s, best speedup "
          f"{max(per_core_best.values(), default=0):.2f}x on up to {max_c} cores")


def effect_plot(fixed_name, fixed_val, vary_name, items, fname):
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for val, pts in items:
        ax.plot([c for c, _ in pts], [s / c for c, s in pts], marker="o", label=f"{vary_name} = {val:,}")
    ax.set_xscale("log", base=2)
    cs = sorted({c for _, pts in items for c, _ in pts})
    ax.set_xticks(cs)
    ax.set_xticklabels([str(c) for c in cs])
    ax.set_ylim(0, 1.15)
    ax.set_xlabel("Cores used (P x T)")
    ax.set_ylabel("Efficiency of fastest P x T split")
    ax.set_title(f"Effect of {vary_name} ({fixed_name} = {fixed_val})", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, fname), dpi=150)
    plt.close(fig)


for k in sorted({k for _, k in best_speedup}):
    items = [(n, best_speedup[(n, kk)]) for n, kk in sorted(best_speedup) if kk == k]
    if len(items) > 1:
        effect_plot("K", k, "N", items, f"effect_of_N_K{k}.png")
for n in sorted({n for n, _ in best_speedup}):
    items = [(k, best_speedup[(nn, k)]) for nn, k in sorted(best_speedup) if nn == n]
    if len(items) > 1:
        effect_plot("N", f"{n:,}", "K", items, f"effect_of_K_N{n}.png")

with open(os.path.join(outdir, "summary.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["N", "K", "mode", "P", "T", "cores", "time_s", "compute_s", "comm_s",
                "speedup", "efficiency", "comm_percent"])
    for row in summary:
        w.writerow([f"{v:.4f}" if isinstance(v, float) else v for v in row])
print(f"graphs and summary.csv written to {outdir}/")
