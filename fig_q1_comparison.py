"""Figures of Question 1 (base case, day d1). Each figure is one function; choose which to draw.

Run from the repository root:
    python fig_q1_comparison.py                          # all figures
    python fig_q1_comparison.py --figs bars,hourly       # only some of them
Figures (written to results/):
    bars2x2  fig_q1_RIC_comparison.png   2x2: peak, hours above cap, exceedance, total cost
    bars     fig_q1_RIC_gap.png          3 panels: peak, exceedance, value against R
    hourly   fig_q1_hourly_import.png    hourly community import against the cap
    gains    fig_q1_member_gains.png     gain of each member under C against R and I    
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

import pandas as pd

from src.data_loader import load_community
from src.community_model import CommunityModel

OUT = Path("results")
LABELS = [r"$\mathcal{R}$", r"$\mathcal{I}$", r"$\mathcal{C}$"]
NAMES = ["no contract", "individual contracts", "community contract"]
COLORS = ["#8c8c8c", "#d95f02", "#1b9e77"]   # R grey (reference), I orange, C green, in every figure
HOURS_TOL_KW = 1e-6                          # an hour counts as above the cap if the excess is larger than this


def solve_base(com):
    """Solve R, I and C on the base contract; return the results and the cap."""
    ct = com.contract
    beta, alpha = ct.tariff_discount_ratio, ct.penalty_DKK_per_kWh
    cap = np.asarray(ct.capacity_limit_kW, dtype=float)
    cap_i = {i: np.asarray(v, dtype=float) for i, v in ct.individual_capacity_limit_kW.items()}
    R = CommunityModel(com.members, "R").build(pooled=False).solve()
    I = CommunityModel(com.members, "I").build(pooled=False, discount=beta, cap_kW=cap_i, penalty=alpha).solve()
    C = CommunityModel(com.members, "C").build(pooled=True, discount=beta, cap_kW=cap, penalty=alpha).solve()
    return [R, I, C], cap


def _bar_panel(ax, title, unit, values, fmt="%.2f"):
    bars = ax.bar(LABELS, values, color=COLORS, width=0.6)
    ax.set_title(title, fontsize=10)
    ax.set_ylabel(unit)
    ax.bar_label(bars, fmt=fmt, fontsize=8, padding=2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.margins(y=0.15)
    return ax


def _save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / name, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {OUT / name}")


def fig_bars_2x2(models, cap):
    """2x2 bars: peak import, hours above the cap, exceedance, total cost."""
    imports = [m.hourly["P_imp"].to_numpy() for m in models]
    over = [np.maximum(P - cap, 0.0) for P in imports]
    fig, axes = plt.subplots(2, 2, figsize=(8, 6))
    _bar_panel(axes[0, 0], "Peak import", "kW", [P.max() for P in imports])
    axes[0, 0].axhline(cap[0], color="black", linestyle="--", linewidth=1, label=f"cap {cap[0]:.2f} kW")
    axes[0, 0].legend(frameon=False, fontsize=8, loc="upper right")
    _bar_panel(axes[0, 1], "Hours above the cap", "h", [int((o > HOURS_TOL_KW).sum()) for o in over], fmt="%d")
    _bar_panel(axes[1, 0], "Exceedance above the cap", "kWh", [o.sum() for o in over])
    _bar_panel(axes[1, 1], "Total cost of the consumers", "DKK/day", [m.objective for m in models])
    fig.tight_layout()
    _save(fig, "fig_q1_RIC_comparison.png")


def fig_bars_gap(models, cap):
    """3 panels: peak import and exceedance (DSO), community savings against R."""
    imports = [m.hourly["P_imp"].to_numpy() for m in models]
    over = [np.maximum(P - cap, 0.0) for P in imports]
    value = [models[0].objective - m.objective for m in models]          # > 0: cheaper than R
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2))
    _bar_panel(axes[0], "Peak import (DSO)", "kW", [P.max() for P in imports])
    axes[0].axhline(cap[0], color="black", linestyle="--", linewidth=1, label=f"cap {cap[0]:.2f} kW")
    axes[0].legend(frameon=False, fontsize=8, loc="upper right")
    _bar_panel(axes[1], "Exceedance above the cap (DSO)", "kWh", [o.sum() for o in over])
    _bar_panel(axes[2], r"Saving against $\mathcal{R}$ (community)", "DKK/day", value, fmt="%+.2f")
    axes[2].axhline(0, color="black", linewidth=0.8)
    fig.tight_layout()
    _save(fig, "fig_q1_RIC_gap.png")


def fig_hourly(models, cap):
    """Hourly community import of R, I and C against the cap; hours where R exceeds the cap shaded."""
    imports = [m.hourly["P_imp"].to_numpy() for m in models]
    hours = np.arange(1, len(cap) + 1)
    fig, ax = plt.subplots(figsize=(8, 4))
    for t, p, c in zip(hours, imports[0], cap):
        if p > c + HOURS_TOL_KW:
            ax.axvspan(t - 0.5, t + 0.5, color="#f4cccc", alpha=0.6, linewidth=0)
    for P, lab, name, color in zip(imports, LABELS, NAMES, COLORS):
        ax.step(hours, P, where="mid", color=color, linewidth=2, label=f"{lab} ({name})")
    ax.step(hours, cap, where="mid", color="black", linestyle="--", linewidth=1, label=f"cap {cap[0]:.2f} kW")
    handles, labels = ax.get_legend_handles_labels()
    handles.append(Patch(facecolor="#f4cccc", alpha=0.6, label=r"hours where $\mathcal{R}$ exceeds the cap"))
    ax.legend(handles=handles, frameon=False, fontsize=8, loc="upper left")
    ax.set_xlabel("Hour")
    ax.set_ylabel("Community import (kW)")
    ax.set_xticks(hours)
    ax.set_xlim(0.5, len(cap) + 0.5)
    ax.set_ylim(bottom=0)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    _save(fig, "fig_q1_hourly_import.png")
    
SETTLEMENT_CSV = OUT / "base" / "d1" / "settlement_members.csv"   # written by: python main.py --settlement
ASSET_GROUPS = [("No assets", ""), ("Battery only", "_B"), ("PV only", "_PV"), ("PV + battery", "_PVB")]


def fig_member_gains():
    """Individual rationality of C: each member's gain against R and against I, grouped by asset class."""
    if not SETTLEMENT_CSV.exists():
        from main import run_settlement

        run_settlement(load_community("base", day="d1"), SETTLEMENT_CSV.parent)
    df = pd.read_csv(SETTLEMENT_CSV)
    suffix = df["consumer_id"].map(lambda i: "_" + i.split("_", 1)[1] if "_" in i else "")
    order = [i for _, s in ASSET_GROUPS for i in sorted(df.loc[suffix == s, "consumer_id"])]
    df = df.set_index("consumer_id").loc[order]
    groups = df.index.map(lambda i: "_" + i.split("_", 1)[1] if "_" in i else "")

    y = np.arange(len(df))
    h = 0.38
    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.barh(y - h / 2, df["gain_vs_R_DKK"], height=h, color=COLORS[0], label=r"gain against $\mathcal{R}$")
    ax.barh(y + h / 2, df["gain_vs_I_DKK"], height=h, color=COLORS[1], label=r"gain against $\mathcal{I}$")
    ax.axvline(0, color="black", linewidth=0.8)
    lo, hi = ax.get_xlim()
    ax.axvspan(lo, 0, color="#f4cccc", alpha=0.4, zorder=0)
    ax.set_xlim(lo, hi)
    ax.set_yticks(y, df.index)
    ax.set_ylim(len(df) - 0.5, -0.5)          # top-to-bottom order, no empty space

    start = 0
    for label, s in ASSET_GROUPS:                    # separators and labels between the asset classes
        n = int((groups == s).sum())
        if n == 0:
            continue
        if start > 0:
            ax.axhline(start - 0.5, color="gray", linewidth=0.6)
        ax.text(1.01, start + (n - 1) / 2, label, transform=ax.get_yaxis_transform(), va="center", fontsize=9)
        start += n
    ax.set_title(r"Gain under $\mathcal{C}$", fontsize=11, fontweight="bold", loc="left")
    ax.set_xlabel("Gain (DKK/day), > 0: better off")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    _save(fig, "fig_q1_member_gains.png")

    tol = 1e-5
    better_R, better_I = df["gain_vs_R_DKK"] > tol, df["gain_vs_I_DKK"] > tol
    print(f"Better off than R: {better_R.sum()} of {len(df)} | than I: {better_I.sum()} of {len(df)} "
          f"| than both: {(better_R & better_I).sum()} of {len(df)}")


FIGURES = ["bars2x2", "bars", "hourly", "gains"]

def run_figures(figs=FIGURES):
    if {"bars2x2", "bars", "hourly"} & set(figs):      # only solve R, I and C when a figure needs them
        com = load_community("base", day="d1")
        models, cap = solve_base(com)
        if "bars2x2" in figs:
            fig_bars_2x2(models, cap)
        if "bars" in figs:
            fig_bars_gap(models, cap)
        if "hourly" in figs:
            fig_hourly(models, cap)
    if "gains" in figs:
        fig_member_gains()

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--figs", default=",".join(FIGURES), help=f"comma-separated, from {FIGURES}")
    run_figures([f.strip() for f in ap.parse_args().figs.split(",")])
