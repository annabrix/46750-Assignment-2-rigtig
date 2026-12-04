"""Figures of Question 1 (base case, day d1). Each figure is one function; choose which to draw.

Run from the repository root:
    python fig_q1_comparison.py                          # all figures
    python fig_q1_comparison.py --figs bars,hourly       # only some of them
Figures (written to results/):
    bars2x2  fig_q1_RIC_comparison.png   2x2: peak, hours above cap, exceedance, total cost
    bars     fig_q1_RIC_gap.png          3 panels: peak, exceedance, value against R
    hourly   fig_q1_hourly_import.png    hourly community import against the cap
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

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
    """3 panels: peak import and exceedance (DSO), value against R (community)."""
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


FIGURES = ["bars2x2", "bars", "hourly"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--figs", default=",".join(FIGURES), help=f"comma-separated, from {FIGURES}")
    figs = [f.strip() for f in ap.parse_args().figs.split(",")]

    com = load_community("base", day="d1")
    models, cap = solve_base(com)
    if "bars2x2" in figs:
        fig_bars_2x2(models, cap)
    if "bars" in figs:
        fig_bars_gap(models, cap)
    if "hourly" in figs:
        fig_hourly(models, cap)