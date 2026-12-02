"""Tables and prescription figures."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data import SETTINGS, SPLIT
from methods import Prescription

OUT_PLOT = Path("outputs/prescriptions.png")


def print_summary(held_df: pd.DataFrame, methods: dict[str, Prescription], results: dict) -> None:
    """Print per-budget held-out top-k regret table, summary stats, and largest-budget prescriptions."""
    names = list(methods)
    col_w = [max(10, len(n)) for n in names]

    print(f"\nHeld-out Top-{results['k']} Regret by Compute Budget (C > 1e15, lower is better):")
    header = f"{'Budget C':>10s} | " + " | ".join(f"{n:>{w}s}" for n, w in zip(names, col_w))
    print(header)
    print("-" * len(header))

    for C in results["budgets"]:
        cells = [f"{results['regret'][n][C]:+{w}.4f}" for n, w in zip(names, col_w)]
        print(f"{C:10.2e} | " + " | ".join(cells))

    print("-" * len(header))
    print(f"{'Mean':>10s} | " + " | ".join(f"{results['mean_regret'][n]:+{w}.4f}" for n, w in zip(names, col_w)))
    print(f"{'Rank sum':>10s} | " + " | ".join(f"{results['total_rank_sum'][n]:{w}d}" for n, w in zip(names, col_w)))

    c_max = results["budgets"][-1]
    best_row = held_df[held_df["C"] == c_max].sort_values("loss").iloc[0]
    pad = max(len(n) for n in names + ["Best run"])
    print(f"\nPrescriptions at C = {c_max:.0e}:")
    for name, model in methods.items():
        cfg = ", ".join(f"{h}={v:.3g}" for h, v in zip(SETTINGS, model.prescribe(c_max)))
        print(f"  {name:{pad}s}: {cfg}")
    best_cfg = ", ".join(f"{h}={float(best_row[h]):.3g}" for h in SETTINGS)
    print(f"  {'Best run':{pad}s}: {best_cfg}")


def plot_prescriptions(
    all_df: pd.DataFrame,
    fit_df: pd.DataFrame,
    held_df: pd.DataFrame,
    envelope: Prescription,
    tabpfn: Prescription,
    out_path: Path = OUT_PLOT,
) -> None:
    """Plot prescribed hyperparameters vs. compute with TabPFN Δ <= 0.01 / 0.03 bands in fit range."""
    near = all_df[all_df["loss"] <= all_df.groupby("C")["loss"].transform("min") + 0.01]
    fbest = fit_df.sort_values(["C", "loss"]).drop_duplicates("C")
    hbest = held_df.sort_values(["C", "loss"]).drop_duplicates("C")
    Cs = np.logspace(11.2, 17, 60)

    ys_env, ys_tab = envelope.prescribe(Cs), tabpfn.prescribe(Cs)
    bands = (tabpfn.interval(0.01), tabpfn.interval(0.03)) if hasattr(tabpfn, "interval") else None

    teal, dark = "#009d9a", "#191919"
    fig, axes = plt.subplots(1, len(SETTINGS), figsize=(24, 4.8), dpi=140)
    for i, (ax, h) in enumerate(zip(axes, SETTINGS)):
        pts = all_df[[h, "C"]].drop_duplicates()
        ax.scatter(pts["C"], pts[h], s=3, color="#dadada", zorder=1, label="tested")
        ax.scatter(near["C"], near[h] * np.exp(np.random.default_rng(i).normal(0, 0.03, len(near))),
                   s=5, color="#00a37a", alpha=0.3, zorder=2, label="runs within 0.01 of best")
        if bands is not None:
            (bs, lo01, hi01), (_, lo03, hi03) = bands
            ax.fill_between(bs, lo03[:, i], hi03[:, i], color=teal, alpha=0.14, lw=0, zorder=3, label="TabPFN Δ ≤ 0.03 (fit range)")
            ax.fill_between(bs, lo01[:, i], hi01[:, i], color=teal, alpha=0.28, lw=0, zorder=3.5, label="TabPFN Δ ≤ 0.01 (fit range)")
        ax.plot(Cs, ys_env[:, i], color=dark, lw=1.6, ls="--", zorder=4, label="Envelope")
        ax.plot(Cs, ys_tab[:, i], color=teal, lw=2.1, zorder=5, label="TabPFN-distilled")
        ax.scatter(fbest["C"], fbest[h], s=26, marker="D", facecolors="white", edgecolors="#d1121f", lw=1.3, zorder=6, label="fit range: best run")
        ax.scatter(hbest["C"], hbest[h], s=26, marker="D", color="#d1121f", zorder=6, label="held out: best run")
        ax.set_xscale("log"); ax.set_yscale("log"); ax.minorticks_off()
        vals = [x for x in sorted(all_df[h].unique()) if (all_df[h] == x).sum() > 100]
        ax.set_yticks(vals); ax.set_yticklabels([f"{x:g}" for x in vals], fontsize=7); ax.tick_params(labelsize=7)
        ax.set_ylim(*((1.5e-4, 0.06) if h == "lr" else (min(vals) / 1.5, max(vals) * 1.6))); ax.set_xlim(1.2e11, 1.3e17)
        ax.axvline(SPLIT, color=dark, lw=1, ls=":")
        ax.set_title(h, loc="left", fontsize=10)

    axes[0].legend(fontsize=6.0, loc="lower left", frameon=False)
    fig.suptitle("Prescriptions fitted on runs up to 1e15 (TabPFN Δ ≤ 0.01 & Δ ≤ 0.03 bands in fit range); held out beyond dotted line", x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    print(f"\nSaved figure to {out_path}", flush=True)
