
"""Run Question 2 experiments.

Examples:
    python main.py --q2-best-response
    python main.py --q2 cap
    python main.py --q2 all
    python main.py --q2-sensitivity
    python main.py --q2-cap-sensitivity
    python main.py --q2-figures
"""

import argparse
from importlib import import_module
from pathlib import Path


import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

plt.rcParams["pdf.fonttype"] = 42

import numpy as np
import pandas as pd
import gurobipy as gp
from gurobipy import GRB

from src.data_loader import load_community
from src.model import FlexibleConsumerModel
from src.q2_report_pricing import (
    solve_central,
    best_response,
    build_dp,
    solve_dp,
    indifference,
)

RESULTS = Path(__file__).resolve().parent / "results"

CAP_FACTORS = [0.9, 1.0, 1.1, 1.3, 1.5]
BETAS = [0, 0.25, 0.5, 0.625, 0.75, 0.875, 1.0]


# ============================================================
# QUESTION 1 BENCHMARKS NEEDED FOR Q2
# ============================================================

def benchmarks(com, *, discount=None, hourly=None, cap=None):
    """Compute individual reference R and contract I costs."""

    R, I = {}, {}
    ct = com.contract
    imports = {"R": [], "I": []}

    for d in com.members:

        reference = (
            FlexibleConsumerModel(d)
            .build()
            .solve()
        )

        individual = (
            FlexibleConsumerModel(d)
            .build(
                discount=ct.tariff_discount_ratio if discount is None else discount,
                cap_kW=(ct.individual_capacity_limit_kW[d.consumer_id] if cap is None
                        else np.asarray(cap) * ct.share[d.consumer_id]),
                penalty=ct.penalty_DKK_per_kWh,
                tariff_over="discounted"
            )
            .solve()
        )
        R[d.consumer_id] = reference.objective
        I[d.consumer_id] = individual.objective
        imports["R"].append(reference.hourly["import"].to_numpy())
        imports["I"].append(individual.hourly["import"].to_numpy())

    if hourly is not None:
        for variant, profiles in imports.items():
            hourly[f"{variant}_import_kW"] = np.sum(profiles, axis=0)

    return R, I


# ============================================================
# FIGURE HELPERS
# ============================================================

PAGE_WIDTH = 17 / 2.54
REFERENCE = "#61676d"
BASE_CASE = "#b7bcc0"
SERIES = {
    "C": ("Centralized C", REFERENCE, "o", "-"),
    "cap": ("Cap-only DP", "#00777f", "s", "--"),
    "bb": ("DP + BB", "#a14c00", "^", "-"),
    "bb_ir": ("DP + BB + IR", "#64488e", "D", "-."),
    "bb_ir_relax": ("Relaxed IR", "#64488e", "D", ":"),
}
FIGURE_STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 9,
    "axes.labelsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "axes.edgecolor": "#aab0b5",
    "xtick.major.size": 3,
    "ytick.major.size": 0,
    "grid.color": "#e6e8ea",
    "grid.linewidth": 0.6,
    "axes.axisbelow": True,
}


def figure_heading(fig, title, setting):
    fig.suptitle(title, x=0.02, ha="left", fontsize=12, fontweight="bold")
    fig.text(0.02, 0.935 if fig.get_figheight() >= 4.5 else 0.90,
             setting, va="top", fontsize=9, color=REFERENCE)


def metric_label(ax, label):
    ax.set_title(label, loc="left")
    ax.grid(axis="y")


def save_figure(fig, folder, *names):
    folder.mkdir(parents=True, exist_ok=True)
    for name in names:
        fig.savefig(folder / (name + ".pdf"))
        fig.savefig(folder / (name + ".png"), dpi=200)
    plt.close(fig)


def format_hours(ax, hour):
    ax.set(xlim=(hour[0] - 0.5, hour[-1] + 0.5),
           xticks=np.unique(np.r_[hour[0], hour[3::4], hour[-1]]), xlabel="Hour of day")


def plot_prices(C, results, figs):
    """Compare posted prices directly with the centralized dual prices."""
    hourly = C["hourly"].set_index("hour")
    binding = hourly.P_imp >= hourly.cap - 1e-6
    data = pd.DataFrame({"C": hourly["lambda"], "C_cap_binding": binding})
    variants = [v for v in ("cap", "bb") if results.get(v, {}).get("has_solution")]
    for variant in variants:
        posted = results[variant]["hourly"].set_index("hour").reindex(hourly.index)
        data[variant] = posted.x
        data[f"{variant}_cap_binding"] = posted.P_imp >= posted.cap - 1e-6
    data.index = data.index + 1
    data.index.name = "hour"
    figs.mkdir(parents=True, exist_ok=True)
    data.to_csv(figs.parent / "q2_hourly_price_comparison.csv")

    with plt.rc_context(FIGURE_STYLE):
        fig, axes = plt.subplots(1 + len(variants), 1, sharex=True, squeeze=False,
                                 figsize=(PAGE_WIDTH, 1.65 + 1.45 * len(variants)))
        axes = axes[:, 0]
        fig.subplots_adjust(left=0.11, right=0.97, bottom=0.14 if not variants else 0.14,
                            top=0.73 if len(variants) < 2 else 0.79, hspace=0.53)
        hour = data.index.to_numpy()
        for ax in axes:
            for t in hour[binding.to_numpy()]:
                ax.axvspan(t - 0.5, t + 0.5, color="#eff0f1", lw=0, zorder=-1)
        axes[0].step(hour, data.C, where="mid", color=REFERENCE, lw=1.5)
        metric_label(axes[0], "Centralized C price (DKK/kWh)")
        title = "Posted prices compared with centralized dual prices"
        for ax, variant in zip(axes[1:], variants):
            label, color, marker, _ = SERIES[variant]
            gap = data[variant] - data.C
            ax.axhline(0, color=REFERENCE, lw=0.85)
            ax.step(hour, gap, where="mid", color=color, lw=1.2)
            ax.plot(hour, gap, ls="none", marker=marker, ms=3.5, color=color)
            metric_label(ax, f"{label} minus C (DKK/kWh)")
            if gap.abs().max() > 0.005:
                t = gap.abs().idxmax()
                align = "right" if t > np.median(hour) else "left"
                callout = (f"{data.loc[t, variant]:.2f} posted ({gap[t]:+.2f} vs. C)"
                           if variant == "bb" else f"{gap[t]:+.2f} at hour {t}")
                ax.annotate(callout, (t, gap[t]),
                            xytext=(-8 if align == "right" else 8, 0),
                            textcoords="offset points", ha=align, va="center", color=color)
                ax.margins(y=0.22)
                if variant == "bb":
                    title = f"The largest budget-balanced price gap is at hour {t}"
        if len(variants) == 2:
            fig.text(0.02, 0.023, "Difference panels use separate vertical scales", fontsize=9)
        figure_heading(fig, title, f"Shading marks the {binding.sum()} hours when C reaches its import cap")
        format_hours(axes[-1], hour)
        save_figure(fig, figs, "fig_q2_hourly_price_comparison")


def plot_gains(com, results, figs):
    """Export the saved member gains and draw the cap-only versus BB report figure."""
    variants = [v for v in ("cap", "bb", "bb_ir_relax", "bb_ir")
                if results.get(v, {}).get("has_solution")]
    if not variants:
        return
    names = [member.consumer_id for member in com.members]
    values = pd.DataFrame({v: results[v]["members"].set_index("consumer_id").gain_vs_R_DKK
                           for v in variants}, index=names)
    figs.mkdir(parents=True, exist_ok=True)
    values.rename_axis("consumer_id").to_csv(figs.parent / "q2_member_gains.csv")
    if {"cap", "bb"}.issubset(variants):
        plot_gain_changes(com, results, values, figs)


def plot_gain_changes(com, results, values, figs):
    """Compare the two settlements while keeping the outside option explicit."""
    groups = {(False, False): "No assets", (False, True): "Battery only",
              (True, False): "PV only", (True, True): "PV + battery"}
    members = {member.consumer_id: member for member in com.members}
    before = results["cap"]["members"].set_index("consumer_id").loc[values.index]
    after = results["bb"]["members"].set_index("consumer_id").loc[values.index]
    cheaper = before[["reference_R_DKK", "reference_I_DKK"]].min(axis=1)
    cheaper_counts = [(cheaper - settlement.cost_DKK < -1e-5).sum()
                      for settlement in (before, after)]
    counts = (values[["cap", "bb"]] < -1e-5).sum()
    delta = values.bb - values.cap
    asset_free = [name for name, member in members.items()
                  if not member.has_pv and not member.has_battery]
    owners = values.index.difference(asset_free)
    title = "How budget balance changes member gains"
    subtitle = "Cap-only DP and DP + BB at the saved base-day prices"
    if (asset_free and len(owners) and (delta[owners] > 1e-5).all()
            and (delta[asset_free].abs() <= 1e-5).all()
            and (values.loc[asset_free, "bb"] < -1e-5).all()):
        title = "Budget balance benefits members with PV or batteries"
        loss = -values.loc[asset_free, "bb"]
        subtitle = f"Members with neither asset still lose {loss.min():.1f}–{loss.max():.1f} DKK/day"

    rows, labels, headers = [], [], []
    for assets, group in groups.items():
        names = [name for name, m in members.items() if (m.has_pv, m.has_battery) == assets]
        if names:
            headers.append((len(labels), group))
            labels.append("")
            for name in sorted(names, key=lambda member: members[member].linear_disutility):
                rows.append((len(labels), name))
                labels.append(f"L{members[name].slope_class}")

    positions, order = zip(*rows)
    note = (f"Against each member’s cheaper option (R or I), {cheaper_counts[0]} → {cheaper_counts[1]} are worse off.\n"
            "Counts use the saved base-day prices. Other supporting prices can change the gains.")
    plot_gain_slide(values, positions, order, labels, headers, title, subtitle, note, figs)


def plot_gain_slide(values, positions, order, labels, headers, title, subtitle, note, figs):
    variants = ["cap", "bb"]
    extent = max(1, values[variants].abs().max().max()) * 1.12
    consumer_labels = dict(zip(positions, order))
    with plt.rc_context(FIGURE_STYLE):
        fig, axes = plt.subplots(1, len(variants), sharex=True, sharey=True,
                                 figsize=(32 / 3, 6), squeeze=False)
        fig.subplots_adjust(left=0.17, right=0.97, top=0.76, bottom=0.20, wspace=0.10)
        fig.text(0.03, 0.95, title, size=17, weight="bold", va="top")
        fig.text(0.03, 0.895, subtitle, size=12, color=REFERENCE, va="top")
        for ax, variant in zip(axes[0], variants):
            label, color, marker, _ = SERIES[variant]
            count = (values[variant] < -1e-5).sum()
            ax.set_title(f"{label}\n{count} worse off vs. R", fontsize=11, pad=8)
            ax.axvspan(-extent, 0, color="#f8e9e9")
            ax.axvline(0, color=REFERENCE, linewidth=1)
            ax.grid(axis="y")
            ax.scatter(values.loc[list(order), variant], positions, c=color, marker=marker, s=29)
            ax.set(xlim=(-extent, extent), ylim=(len(labels) - 0.4, -0.55),
                   xticks=[-20, -10, 0, 10, 20], yticks=range(len(labels)), yticklabels=[consumer_labels.get(y, "") for y in range(len(labels))])
        for y, group in headers:
            axes[0, 0].text(-0.34, y, group, transform=axes[0, 0].get_yaxis_transform(),
                            va="center", weight="bold", fontsize=10)
        fig.supxlabel("Member gain relative to no-contract R (DKK/day)", fontsize=11, y=0.12)
        fig.text(0.03, 0.035, note, fontsize=10, color=REFERENCE)
        save_figure(fig, figs, "fig_q2_member_gains_slide")



# ============================================================
# STEP 1: VALIDATE MEMBERS' BEST RESPONSES
# ============================================================

def run_best_response(com, output):

    output.mkdir(parents=True, exist_ok=True)

    C = solve_central(com)

    lam = C["hourly"]["lambda"].to_numpy()

    rows = []

    for d in com.members:

        i = d.consumer_id

        r = best_response(d, lam)

        # Cost of original C dispatch at internal prices
        original = float(
            lam @ C["q"][i] + C["D"][i]
        )

        rows.append({
            "consumer_id": i,
            "cost_at_C_dispatch": original,
            "best_response_cost": r["cost"],
            "optimality_gap": original - r["cost"],
        })

    df = pd.DataFrame(rows)

    if df.optimality_gap.abs().max() > 1e-5:
        raise RuntimeError("Central dispatch failed best-response validation")

    df.to_csv(
        output / "q2_best_response_validation.csv",
        index=False
    )

    print(df.round(7).to_string(index=False))

    print(
        "Maximum |member optimality gap|:",
        df.optimality_gap.abs().max()
    )



# ============================================================
# STEP 4: INDIVIDUAL BENEFITS
# ============================================================

def add_benefits(r, R, I, com):

    if not r["has_solution"]:
        return

    members = r["members"]
    inputs = {d.consumer_id: d for d in com.members}
    members["archetype"] = members.consumer_id.map(
        {i: d.archetype for i, d in inputs.items()}
    )
    members["disutility_DKK_per_kWh"] = members.consumer_id.map(
        {i: d.linear_disutility for i, d in inputs.items()}
    )
    load_columns = [f"load_{t}" for t in range(len(com.energy_price))]
    reference = np.array([inputs[i].reference_load for i in members.consumer_id])
    members["absolute_load_deviation_kWh"] = np.abs(
        members[load_columns].to_numpy() - reference
    ).sum(axis=1)

    members["reference_R_DKK"] = (
        members.consumer_id.map(R)
    )

    members["reference_I_DKK"] = (
        members.consumer_id.map(I)
    )

    members["gain_vs_R_DKK"] = (
        members.reference_R_DKK - members.cost_DKK
    )

    members["gain_vs_I_DKK"] = (
        members.reference_I_DKK - members.cost_DKK
    )

    r["compensation_DKK"] = (-members.gain_vs_R_DKK).clip(lower=0).sum()
    r["n_IR_violations"] = int(
        (members.gain_vs_R_DKK < -1e-5).sum()
    )


def save_result(r, output):

    if r.get("has_solution"):
        output.mkdir(parents=True, exist_ok=True)

        r["hourly"].to_csv(
            output / f"DP_{r['variant']}_hourly.csv",
            index=False
        )

        r["members"].to_csv(
            output / f"DP_{r['variant']}_members.csv",
            index=False
        )


# ============================================================
# STEP 4: MINIMUM IR RELAXATION IF BB+IR IS INFEASIBLE
# ============================================================

def ir_relaxation(
    com,
    R,
    *,
    beta=None,
    limit=300,
    central=None,
    warm_start=None,
    price_bound=None,
    verbose=False
):
    """Minimize total IR violations, then welfare."""

    b = build_dp(
        com,
        "bb_ir_relax",
        R,
        discount=beta,
        cap=None if central is None else central["hourly"].cap.to_numpy(),
        price_bound=price_bound,
        min_relax=True,
        verbose=verbose
    )

    if central is not None:
        b["model"].addConstr(b["welfare"] >= central["cost"] - 1e-7)
        b["model"].addConstr(
            gp.quicksum(b["relax"].values())
            >= max(0, central["cost"] - sum(R.values()) - 1e-7)
        )
    if warm_start and warm_start["has_solution"]:
        costs = warm_start["members"].set_index("consumer_id").cost_DKK
        for variable in b["model"].getVars():
            if variable.VarName in warm_start["start"]:
                variable.Start = warm_start["start"][variable.VarName]
        for member, slack in b["relax"].items():
            slack.Start = max(0, costs[member] - R[member])

    fixed_result = None
    if central is not None:
        fixed_bundle = build_dp(
            com, "bb_ir_relax", R, discount=beta, cap=central["hourly"].cap.to_numpy(),
            price_bound=price_bound, min_relax=True, fixed_dispatch=central["start"],
            verbose=verbose,
        )
        fixed_result = solve_dp(fixed_bundle, time_limit=min(limit, 5), verbose=verbose)
        if fixed_result["has_solution"]:
            for variable in b["model"].getVars():
                variable.Start = fixed_result["start"].get(variable.VarName, GRB.UNDEFINED)

    first = solve_dp(
        b,
        time_limit=limit,
        verbose=verbose
    )

    first["IR_relax_lower_bound_DKK"] = first["objective_bound"]
    if fixed_result and fixed_result["has_solution"]:
        first["runtime_s"] += fixed_result["runtime_s"]
        if not first["has_solution"]:
            first = {
                **fixed_result,
                "status": first["status"],
                "mip_gap": abs(fixed_result["solver_objective"] - first["objective_bound"]) / max(1e-12, abs(fixed_result["solver_objective"])),
                "objective_bound": first["objective_bound"],
                "IR_relax_lower_bound_DKK": first["IR_relax_lower_bound_DKK"],
                "runtime_s": first["runtime_s"],
            }
        first["IR_relax_at_C_DKK"] = fixed_result["solver_objective"]
    if first["status"] != "OPTIMAL":
        return first

    minimum = first["solver_objective"]

    m = b["model"]

    m.addConstr(
        gp.quicksum(b["relax"].values())
        <= minimum + 1e-6,
        name="fix_minimum_IR_relaxation"
    )

    m.setObjective(
        b["welfare"],
        GRB.MINIMIZE
    )

    second = solve_dp(
        b,
        time_limit=limit,
        verbose=verbose
    )

    if second["has_solution"]:
        second["runtime_s"] += first["runtime_s"]
    else:
        second = first
    second["IR_relax_at_C_DKK"] = first.get("IR_relax_at_C_DKK", np.nan)
    second["IR_relax_lower_bound_DKK"] = first["objective_bound"]
    second["minimum_IR_relax_DKK"] = minimum

    return second


# ============================================================
# STEPS 2-4: RUN DYNAMIC PRICING VARIANTS
# ============================================================

def run_variants(
    com,
    output,
    requested,
    limit,
    price_bound,
    verbose,
    check_indifference
):

    output.mkdir(parents=True, exist_ok=True)
    figs = output / "figures"

    C = solve_central(com)
    R, I = benchmarks(com, hourly=C["hourly"])

    print(
        f"Central C benchmark: "
        f"{C['cost']:.4f} DKK/day"
    )

    options = ("cap", "bb", "bb_ir") if requested == "all" else (requested,)
    if requested == "bb_ir_relax":
        options = ("bb",)
        results = solve_variants(com, C, R, I, options, limit, price_bound, verbose)
        relaxed = ir_relaxation(
            com, R, limit=limit, central=C, warm_start=results["bb"],
            price_bound=price_bound, verbose=verbose,
        )
        add_benefits(relaxed, R, I, com)
        validate_dispatch(com, relaxed)
        results["bb_ir_relax"] = relaxed
    else:
        results = solve_variants(com, C, R, I, options, limit, price_bound, verbose)
    for result in results.values():
        save_result(result, output)
    central = save_central(C, com, R, I, output)
    if requested == "all" or requested == "bb_ir_relax":
        diagnostic = fixed_dispatch_diagnostic(com, C, R, I, limit, price_bound, verbose)
        save_result(diagnostic, output)
        pd.DataFrame([result_record(diagnostic, C, R, I)]).to_csv(
            output / "q2_fixed_dispatch_diagnostic.csv", index=False
        )

    overview = pd.DataFrame([result_record(r, C, R, I) for r in (central, *results.values())])
    overview.to_csv(output / "q2_overview.csv", index=False)
    print(overview.to_string(index=False))

    # Generate figures for the report
    plot_prices(C, results, figs)
    plot_gains(com, results, figs)

    if check_indifference or requested == "all":
        ranges = []
        for variant, prices in (
            ("C", C["hourly"]["lambda"]),
            *((v, r["hourly"].x) for v, r in results.items()
              if v in ("cap", "bb") and r["status"] == "OPTIMAL"),
        ):
            check = indifference(com, prices.to_numpy(), include_all=True)
            ranges.append(check.assign(variant=variant))
            print(f"{variant}: {check.indifferent.sum()} indifferent member-hours")
        responses = pd.concat(ranges, ignore_index=True)
        responses.to_csv(output / "q2_response_ranges.csv", index=False)
        responses.loc[responses.indifferent].to_csv(output / "q2_indifference_hours.csv", index=False)

    print("Results saved in:", output)


# ============================================================
# STEP 5: TARIFF DISCOUNT SENSITIVITY
# ============================================================

def solve_variants(com, C, R, I, options, limit, price_bound, verbose, beta=None, *, relax_ir=True):
    results = {}
    for variant in options:
        print(f"Solving DP {variant} (discount={beta})", flush=True)
        results[variant] = solve_variant(
            com, C, R, variant, limit, price_bound, verbose, beta,
            previous=results.get("bb") if variant == "bb_ir" else None,
        )
    strict = results.get("bb_ir")
    if relax_ir and strict and not strict["has_solution"]:
        print("Solving minimum IR relaxation", flush=True)
        relaxed = ir_relaxation(
            com, R, beta=beta, limit=limit, central=C,
            price_bound=price_bound, verbose=verbose, warm_start=results.get("bb"),
        )
        results["bb_ir_relax"] = relaxed
        if relaxed["IR_relax_lower_bound_DKK"] > 1e-5:
            strict["status"] = "INFEASIBLE"
            strict.setdefault("proof", "Positive lower bound on total IR relaxation")
        elif relaxed["has_solution"] and relaxed["total_IR_relax_DKK"] <= 1e-7:
            strict.update({**relaxed, "variant": "bb_ir", "status": "FEASIBLE",
                           "mip_gap": np.nan, "objective_bound": C["cost"],
                           "proof": "Zero-slack relaxation incumbent"})
    for result in results.values():
        add_benefits(result, R, I, com)
        validate_dispatch(com, result)
    budget_balanced = results.get("bb")
    if budget_balanced and budget_balanced["has_solution"]:
        add_fixed_transfers(budget_balanced)
    return results



def validate_dispatch(com, result):
    if not result["has_solution"]:
        return
    hourly = result["hourly"]
    prices = hourly.x.to_numpy()
    bill = (
        hourly.discounted_import_price * hourly.P_imp
        - hourly.discounted_export_price * hourly.P_exp
        + com.contract.penalty_DKK_per_kWh * (hourly.P_imp - hourly.cap).clip(lower=0)
    ).sum()
    result["max_bill_error_DKK"] = abs(bill - result["grid_cost_DKK"])
    if result["max_bill_error_DKK"] > 1e-5 or result["max_primal_violation"] > 1e-5:
        raise RuntimeError("Dispatch failed contract billing or primal feasibility validation")
    costs = result["members"].set_index("consumer_id").cost_DKK
    gap = max(
        abs(costs[d.consumer_id] - best_response(d, prices)["cost"])
        for d in com.members
    )
    result["max_best_response_gap_DKK"] = gap
    if gap > 1e-4:
        raise RuntimeError("Posted dispatch failed independent best-response validation")
    if result["variant"] != "cap" and abs(result["budget_surplus_DKK"]) > 1e-5:
        raise RuntimeError("Budget-balanced dispatch failed settlement validation")
    if result["variant"] == "bb_ir" and result["n_IR_violations"]:
        raise RuntimeError("Strict BB+IR dispatch failed individual-rationality validation")

def add_fixed_transfers(result):
    """Calculate budget-neutral transfers for a known BB dispatch."""
    members = result["members"]
    gains = members.gain_vs_R_DKK
    compensation = (-gains).clip(lower=0)
    savings = gains.clip(lower=0)
    total_compensation = float(compensation.sum())
    available_savings = float(savings.sum())
    result["BB_fixed_transfer_feasible"] = total_compensation <= available_savings + 1e-7
    if result["BB_fixed_transfer_feasible"]:
        contributions = savings
        if available_savings:
            contributions = savings * (total_compensation / available_savings)
        members["fixed_transfer_received_DKK"] = compensation - contributions
        members["gain_with_fixed_transfer_DKK"] = gains + members.fixed_transfer_received_DKK
        result["BB_fixed_transfer_volume_DKK"] = total_compensation
        if (abs(members.fixed_transfer_received_DKK.sum()) > 1e-6
                or members.gain_with_fixed_transfer_DKK.min() < -1e-6):
            raise RuntimeError("Fixed transfers failed budget balance or individual rationality")


def solve_variant(com, C, R, variant, limit, price_bound, verbose, beta, previous):
    # Under BB, the sum of member costs equals total welfare cost.
    if variant == "bb_ir" and C["cost"] > sum(R.values()) + 1e-5:
        return {
            "variant": variant, "status": "INFEASIBLE", "has_solution": False,
            "mip_gap": np.nan, "runtime_s": 0.0,
            "proof": "Central cost exceeds aggregate outside option",
        }
    if (
        variant == "bb_ir" and previous and previous["status"] == "OPTIMAL"
        and all(row.cost_DKK <= R[row.consumer_id] + 1e-7
                for row in previous["members"].itertuples())
    ):
        return {**previous, "variant": variant, "proof": "BB solution satisfies IR"}
    return solve_pricing(com, C, R, variant, limit, price_bound, verbose, beta, previous)


def alternate_bb_start(com, R, settings, limit):
    """Try nearby centralized schedules as starts for the unrestricted BB solve."""
    best = None
    runtime = 0.0
    cap = settings["cap"]
    for scale in (0.8, 0.88, 0.9, 1.1, 1.2):
        dispatch = solve_central(com, discount=settings["discount"], cap=scale * cap)
        start = dispatch["start"]
        for t, limit_kW in enumerate(cap):
            start[f"E[{t}]"] = max(0, start[f"P_imp[{t}]"] - limit_kW)
        trial = build_dp(com, "bb", R, fixed_dispatch=start, **settings)
        candidate = solve_dp(trial, time_limit=min(limit, 5), verbose=settings["verbose"])
        runtime += dispatch["runtime_s"] + candidate["runtime_s"]
        if (candidate["has_solution"] and
                (best is None or candidate["solver_objective"] < best["solver_objective"])):
            best = candidate
    return best, runtime


def solve_pricing(com, C, R, variant, limit, price_bound, verbose, beta, previous):
    settings = dict(discount=beta, cap=C["hourly"].cap.to_numpy(),
                    price_bound=price_bound, verbose=verbose)
    bundle = build_dp(com, variant, R, fixed_dispatch=C["start"], **settings)
    supported = solve_dp(bundle, time_limit=min(limit, 5), verbose=verbose)
    if supported["has_solution"]:
        supported.update(status="OPTIMAL", mip_gap=0.0, objective_bound=C["cost"],
                         proof="Central dispatch supported by feasible prices")
        return supported

    start = previous if previous and previous["has_solution"] else None
    candidate = None
    runtime = supported["runtime_s"]
    if variant == "bb":
        candidate, extra = alternate_bb_start(com, R, settings, limit)
        runtime += extra
        start = candidate

    bundle = build_dp(com, variant, R, **settings)
    model = bundle["model"]
    if variant == "bb_ir":
        model.addConstr(bundle["welfare"] <= sum(R.values()))
    model.addConstr(bundle["welfare"] >= C["cost"] - 1e-7)
    if start:
        for variable in model.getVars():
            variable.Start = start["start"].get(variable.VarName, GRB.UNDEFINED)
    result = solve_dp(bundle, time_limit=limit, verbose=verbose)
    if candidate and (not result["has_solution"] or
                      candidate["solver_objective"] < result["solver_objective"] - 1e-7):
        if result["status"] in ("INFEASIBLE", "OPTIMAL"):
            raise RuntimeError("BB search contradicted a feasible supporting-price LP")
        incumbent = candidate["solver_objective"]
        bound = result["objective_bound"]
        result = {
            **candidate,
            "status": result["status"],
            "objective_bound": bound,
            "mip_gap": abs(incumbent - bound) / max(1e-12, abs(incumbent)),
            "runtime_s": result["runtime_s"],
            "proof": "Feasible supporting-price LP at an alternate dispatch",
        }
    result["runtime_s"] += runtime
    return result


def save_central(C, com, R, I, output):
    C["hourly"].to_csv(output / "C_hourly.csv", index=False)
    prices = C["hourly"]["lambda"].to_numpy()
    rows = [
        {
            "consumer_id": i,
            "cost_DKK": float(prices @ q + C["D"][i]),
            **{f"load_{t}": value for t, value in enumerate(C["load"][i])},
            **{f"q_{t}": value for t, value in enumerate(q)},
        }
        for i, q in C["q"].items()
    ]
    result = {
        "variant": "C", "status": "OPTIMAL", "has_solution": True,
        "objective_DKK": C["cost"], "solver_objective": C["cost"],
        "objective_bound": C["cost"], "mip_gap": 0.0, "runtime_s": C["runtime_s"],
        "peak_import_kW": C["hourly"].P_imp.max(), "cap_exceedance_kWh": C["hourly"].E.sum(),
        "budget_surplus_DKK": sum(prices @ q for q in C["q"].values()) - C["grid_cost"],
        "max_primal_violation": C["max_primal_violation"],
        "max_bill_error_DKK": C["max_bill_error_DKK"],
        "members": pd.DataFrame(rows),
    }
    add_benefits(result, R, I, com)
    result["members"].to_csv(output / "C_members.csv", index=False)
    pd.Series(C["start"], name="value").rename_axis("variable").to_csv(output / "C_dispatch.csv")
    return result


def result_record(result, C, R, I):
    cost = result.get("objective_DKK", np.nan)
    losing = ""
    if result["has_solution"]:
        losing = ",".join(result["members"].loc[
            lambda members: members.gain_vs_R_DKK < -1e-5, "consumer_id"
        ])
    hourly = C["hourly"]
    return {
        "variant": result["variant"],
        "status": result["status"],
        "has_solution": result["has_solution"],
        "feasibility": (
            "feasible" if result["has_solution"] else
            "infeasible" if result["status"] == "INFEASIBLE" else "unresolved"
        ),
        "proof": result.get("proof", ""),
        "C_cost_DKK": C["cost"],
        "R_cost_DKK": sum(R.values()),
        "I_cost_DKK": sum(I.values()),
        "DP_cost_DKK": cost,
        "efficiency_loss_DKK": cost - C["cost"],
        "savings_vs_R_DKK": sum(R.values()) - cost,
        "R_exceedance_kWh": (hourly.R_import_kW - hourly.cap).clip(lower=0).sum(),
        "I_exceedance_kWh": (hourly.I_import_kW - hourly.cap).clip(lower=0).sum(),
        "R_peak_import_kW": hourly.R_import_kW.max(),
        "I_peak_import_kW": hourly.I_import_kW.max(),
        "C_exceedance_kWh": C["hourly"].E.sum(),
        "C_peak_import_kW": C["hourly"].P_imp.max(),
        "cap_exceedance_kWh": result.get("cap_exceedance_kWh", np.nan),
        "peak_import_kW": result.get("peak_import_kW", np.nan),
        "budget_surplus_DKK": result.get("budget_surplus_DKK", np.nan),
        "compensation_DKK": result.get("compensation_DKK", np.nan),
        "solver_objective": result.get("solver_objective", np.nan),
        "solver_bound": result.get("objective_bound", np.nan),
        "IR_violations_R": result.get("n_IR_violations", np.nan),
        "members_worse_off_than_R": losing,
        "BB_fixed_transfer_feasible": result.get("BB_fixed_transfer_feasible"),
        "BB_fixed_transfer_volume_DKK": result.get("BB_fixed_transfer_volume_DKK", np.nan),
        "min_IR_relax_DKK": result.get("minimum_IR_relax_DKK", np.nan),
        "IR_relax_lower_bound_DKK": result.get("IR_relax_lower_bound_DKK", np.nan),
        "IR_relax_at_C_DKK": result.get("IR_relax_at_C_DKK", np.nan),
        "IR_relax_incumbent_DKK": result.get("total_IR_relax_DKK", np.nan)
        if result["variant"] == "bb_ir_relax" else np.nan,
        "welfare_lower_bound_DKK": result.get("objective_bound", np.nan)
        if result["variant"] != "bb_ir_relax" else np.nan,
        "mip_gap": result["mip_gap"],
        "runtime_s": result["runtime_s"],
        **{key: result.get(key, np.nan) for key in (
            "max_payment_gap", "max_stationarity", "max_complementarity", "max_meter_gap",
            "max_best_response_gap_DKK", "max_primal_violation", "max_bill_error_DKK"
        )},
    }


def fixed_dispatch_diagnostic(com, C, R, I, limit, price_bound, verbose):
    bundle = build_dp(
        com, "bb_ir_relax", R, cap=C["hourly"].cap.to_numpy(), price_bound=price_bound,
        fixed_dispatch=C["start"], min_relax=True, verbose=verbose,
    )
    result = solve_dp(bundle, time_limit=limit, verbose=verbose)
    add_benefits(result, R, I, com)
    validate_dispatch(com, result)
    result["variant"] = "fixed_C"
    result["proof"] = "Supporting-price LP for this fixed central dispatch"
    return result


def run_sensitivity(com, output, limit, price_bound, verbose, *, by_cap=False):
    output.mkdir(parents=True, exist_ok=True)
    records = []
    axis = "cap_factor" if by_cap else "beta"
    for value in CAP_FACTORS if by_cap else BETAS:
        beta = 0.75 if by_cap else value
        cap = (
            com.contract.capacity_limit_kW * (value / com.contract.capacity_limit_daily_energy_factor)
            if by_cap else None
        )
        C = solve_central(com, discount=beta, cap=cap)
        R, I = benchmarks(com, discount=beta, hourly=C["hourly"], cap=cap)
        results = solve_variants(
            com, C, R, I, ("cap", "bb", "bb_ir"), limit, price_bound, verbose, beta,
            relax_ir=False,
        )
        case_output = output / "sensitivity" / f"{axis}_{value:g}"
        case_output.mkdir(parents=True, exist_ok=True)
        central = save_central(C, com, R, I, case_output)
        for result in (central, *results.values()):
            records.append({
                axis: value, "discount": beta, "cap_kW": C["hourly"].cap.iloc[0],
                **result_record(result, C, R, I),
            })
            if result["variant"] != "C":
                save_result(result, case_output)
        sweep = pd.DataFrame(records)
        sweep.to_csv(output / f"q2_sensitivity_{axis}.csv", index=False)
    print("Saved:", output)


def redraw_figures(com, output):
    """Recreate the price and member-gains figures from the saved results."""
    figs = output / "figures"
    C = {"hourly": pd.read_csv(output / "C_hourly.csv")}
    results = {}
    for row in pd.read_csv(output / "q2_overview.csv").to_dict("records"):
        variant = row["variant"]
        if variant == "C" or not row["has_solution"]:
            continue
        results[variant] = {
            **row,
            "minimum_IR_relax_DKK": row["min_IR_relax_DKK"],
            "hourly": pd.read_csv(output / f"DP_{variant}_hourly.csv"),
            "members": pd.read_csv(output / f"DP_{variant}_members.csv"),
        }
    plot_prices(C, results, figs)
    plot_gains(com, results, figs)
# ============================================================
# MAIN: COMMAND-LINE OPTIONS
# ============================================================

REPORT_TOOLS = {
    "tables": ("q2_tables", "write_tables"),
    "audit": ("q2_audit", "audit"),
    "member-costs": ("q2_member_costs", "run"),
    "ir-diagnostic": ("q2_ir_diagnostic", "run"),
    "kkt-pair": ("q2_kkt_pair", "run"),
    "sensitivity-tables": ("q2_sensitivity_tables", "run"),
}


def add_arguments(parser):
    parser.add_argument(
        "--q2-best-response",
        action="store_true"
    )

    parser.add_argument(
        "--q2",
        nargs="?",
        const="all",
        choices=["cap", "bb", "bb_ir", "bb_ir_relax", "all"],
        help="solve the selected Q2 report variant (default when passed without a value: all)"
    )

    parser.add_argument(
        "--q2-indifference",
        action="store_true"
    )

    parser.add_argument(
        "--q2-sensitivity",
        action="store_true"
    )

    parser.add_argument("--q2-cap-sensitivity", action="store_true")
    parser.add_argument("--q2-figures", action="store_true", help="Redraw the price and member-gains figures from CSVs")
    parser.add_argument("--q2-report", choices=REPORT_TOOLS,
                        help="run a Q2 report diagnostic or table generator on base/d1 results")

    parser.add_argument(
        "--q2-time-limit",
        type=float,
        default=300
    )

    parser.add_argument(
        "--q2-price-bound",
        type=float,
        default=None
    )

    parser.add_argument(
        "--q2-verbose",
        action="store_true"
    )


def run_experiments(args, com, output):
    if args.q2_best_response:
        run_best_response(com, output)

    if args.q2:
        run_variants(
            com,
            output,
            args.q2,
            args.q2_time_limit,
            args.q2_price_bound,
            args.q2_verbose,
            args.q2_indifference
        )

    if args.q2_sensitivity:
        run_sensitivity(
            com,
            output,
            args.q2_time_limit,
            args.q2_price_bound,
            args.q2_verbose
        )

    if args.q2_cap_sensitivity:
        run_sensitivity(com, output, args.q2_time_limit, args.q2_price_bound,
                        args.q2_verbose, by_cap=True)

    if args.q2_figures:
        redraw_figures(com, output)

    if args.q2_report:
        module, function = REPORT_TOOLS[args.q2_report]
        getattr(import_module(module), function)(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--community", default="base")
    parser.add_argument("--day", default="d1")
    add_arguments(parser)
    args = parser.parse_args()
    if args.q2_report and (args.community, args.day) != ("base", "d1"):
        parser.error("--q2-report requires the base community and day d1")
    if any((args.q2_report, args.q2, args.q2_best_response, args.q2_sensitivity,
            args.q2_cap_sensitivity, args.q2_figures)):
        com = load_community(args.community, day=args.day)
        run_experiments(args, com, RESULTS / args.community / args.day / "Q2")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
