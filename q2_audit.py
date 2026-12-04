"""Audit the saved Question 2 results and regenerate the report exports."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from q2_main import redraw_figures
from q2_tables import number, write_tables
from src.q2_report_pricing import GRB, best_response, build_dp, indifference
from src.data_loader import load_community

ATOL = 1e-5
IR_TOL = 1e-5
EXPECTED_COUNTS = {"C": 220, "cap": 274, "bb": 282, "archived_cap": 266}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def close(actual, expected, message, *, atol=ATOL):
    check(np.allclose(actual, expected, rtol=0, atol=atol), message)


def read(folder, stem):
    return pd.read_csv(folder / f"{stem}.csv", float_precision="round_trip")


def audit_case(com, folder, row, reference):
    label = f"{folder.name}/{row.variant}"
    if not row.has_solution:
        check(pd.isna(row.DP_cost_DKK) and pd.isna(row.solver_objective)
              and pd.isna(row.mip_gap), f"{label}: missing incumbent fields")
        if row.feasibility == "infeasible":
            check(row.status == "INFEASIBLE" and row.C_cost_DKK > row.R_cost_DKK + ATOL,
                  f"{label}: analytical infeasibility evidence")
        else:
            check(row.status == "TIME_LIMIT" and row.feasibility == "unresolved",
                  f"{label}: unresolved status")
            check(np.isfinite(row.solver_bound) and row.solver_bound <= row.R_cost_DKK + ATOL,
                  f"{label}: solver bound missing or inconsistent with the IR cutoff")
        return None

    stem = "C" if row.variant == "C" else f"DP_{row.variant}"
    hours = read(folder, f"{stem}_hourly").sort_values("hour")
    members = read(folder, f"{stem}_members").set_index("consumer_id").loc[reference.index]
    prices = hours["lambda" if row.variant == "C" else "x"].to_numpy()
    net = members[[f"q_{int(t)}" for t in hours.hour]].to_numpy()
    payments = net @ prices
    physical = members.cost_DKK - payments if row.variant == "C" else members.physical_cost_DKK
    if row.variant == "C":
        load = members[[f"load_{int(t)}" for t in hours.hour]].to_numpy()
        preferences = {member.consumer_id: member for member in com.members}
        ordered = [preferences[i] for i in members.index]
        disutility = (np.abs(load - np.array([m.reference_load for m in ordered])).sum(axis=1)
                      * np.array([m.linear_disutility for m in ordered]))
        dispatch = read(folder, "C_dispatch").set_index("variable").value
        pv_cost = np.array([m.pv_marginal_cost * sum(
            dispatch[f"pv[{m.consumer_id}][{t}]"] for t in hours.hour
        ) for m in ordered])
        close(physical, disutility + pv_cost, f"{label}: centralized physical costs")
    else:
        close(payments, members.payment_DKK, f"{label}: posted-price payments")
        close(payments + physical, members.cost_DKK, f"{label}: member costs")

    close(hours.P_imp - hours.P_exp, net.sum(axis=0), f"{label}: meter balance")
    close(hours.P_imp * hours.P_exp, 0, f"{label}: import/export exclusivity")
    exceed = (hours.P_imp - hours.cap).clip(lower=0)
    close(hours.E, exceed, f"{label}: exceedance")
    close(hours.cap, row.cap_kW, f"{label}: saved cap")
    import_price = com.energy_price + (1 - row.discount) * com.import_tariff
    export_price = com.energy_price - (1 - row.discount) * com.export_tariff
    close(hours.discounted_import_price, import_price, f"{label}: import price")
    close(hours.discounted_export_price, export_price, f"{label}: export price")
    bill = (import_price @ hours.P_imp - export_price @ hours.P_exp
            + com.contract.penalty_DKK_per_kWh * exceed.sum())
    welfare = bill + physical.sum()
    budget_residual = payments.sum() - bill
    close([welfare, budget_residual, exceed.sum(), hours.P_imp.max()],
          [row.DP_cost_DKK, row.budget_surplus_DKK, row.cap_exceedance_kWh, row.peak_import_kW],
          f"{label}: cost, surplus, exceedance or peak")
    if row.variant in ("bb", "bb_ir", "bb_ir_relax", "fixed_C"):
        close(budget_residual, 0, f"{label}: budget balance")

    close(members.reference_R_DKK, reference, f"{label}: member outside options")
    gains = reference - members.cost_DKK
    close(gains, members.gain_vs_R_DKK, f"{label}: gains")
    close([(-gains).clip(lower=0).sum(), (gains < -IR_TOL).sum(), welfare - row.C_cost_DKK,
           reference.sum() - welfare],
          [row.compensation_DKK, row.IR_violations_R, row.efficiency_loss_DKK, row.savings_vs_R_DKK],
          f"{label}: losses, IR count, efficiency or savings")
    if row.variant == "bb_ir":
        check((gains >= -IR_TOL).all(), f"{label}: strict participation")
    if row.variant in ("bb_ir_relax", "fixed_C"):
        close(members.IR_relax_DKK, (-gains).clip(lower=0), f"{label}: member slacks")
        slack = members.IR_relax_DKK.sum()
        expected_objective = slack if pd.isna(row.min_IR_relax_DKK) or row.variant == "fixed_C" else welfare
    else:
        expected_objective = welfare
    close(row.solver_objective, expected_objective, f"{label}: incumbent objective")
    check(row.status in ("OPTIMAL", "TIME_LIMIT") and row.feasibility == "feasible",
          f"{label}: status of saved incumbent")
    check(row.solver_bound <= row.solver_objective + ATOL, f"{label}: minimization bound")
    if abs(row.solver_objective) > ATOL:
        gap = abs(row.solver_bound - row.solver_objective) / abs(row.solver_objective)
        close(row.mip_gap, gap, f"{label}: relative gap")
    if row.status == "OPTIMAL":
        check(row.mip_gap <= 1e-4, f"{label}: optimality tolerance")
    return hours, members


def replay_base(com, folder, hourly, members, fixed, fixed_members):
    prices = read(folder, "q2_hourly_price_comparison").set_index("hour")
    archived = read(folder, "q2_archived_cap_response_ranges")
    archived_prices = archived.groupby("hour").fixed_price_DKK_per_kWh
    check(archived_prices.nunique().eq(1).all(), "Archived prices differ within an hour")
    vectors = {v: prices[v].to_numpy() for v in ("C", "cap", "bb")}
    vectors["archived_cap"] = archived_prices.first().to_numpy()
    saved = read(folder, "q2_response_ranges")
    end = len(prices)
    columns = ["load_range_kWh", "q_range_kWh"]
    for variant, vector in vectors.items():
        replay = indifference(com, vector, tol=1e-7, include_all=True)
        old = archived if variant == "archived_cap" else saved.loc[saved.variant.eq(variant)]
        keys = ["consumer_id", "hour"]
        replay = replay.set_index(keys).sort_index()
        old = old.set_index(keys).sort_index()
        check(replay.index.equals(old.index) and len(replay) == 384, f"{variant}: range index")
        close(replay[columns], old[columns], f"{variant}: saved response ranges", atol=1e-6)
        count = (replay[columns] > 1e-4).any(axis=1)
        check(count.equals(replay.indifferent) and count.equals(old.indifferent)
              and count.sum() == EXPECTED_COUNTS[variant], f"{variant}: indifference flags/count")
    # The saved BB schedule is member-optimal at the actual spiking prices.
    for member in com.members:
        i = member.consumer_id
        response = best_response(member, vectors["bb"])
        close(response["cost"], members.loc[i, "cost_DKK"], f"{i}: BB best response")
    spike = int(np.abs(vectors["bb"] - vectors["C"]).argmax())
    close([spike + 1, vectors["bb"][spike]], [20, 15.925516240766363], "Saved BB price spike")

    dispatch = read(folder, "C_dispatch").set_index("variable").value.to_dict()
    central_members = read(folder, "C_members").set_index("consumer_id").loc[members.index]
    columns = [f"{family}_{t}" for family in ("q", "load") for t in range(end)]
    close(members[columns], central_members[columns], "Base BB and C saved loads and exchanges")
    close(fixed_members[columns], central_members[columns], "Fixed LP and saved C loads and exchanges")
    reference = members.reference_R_DKK.to_dict()
    bundle = build_dp(com, "bb_ir_relax", reference, min_relax=True,
                      fixed_dispatch=dispatch, cap=hourly.cap.to_numpy())
    model = bundle["model"]
    check(bundle["x"][spike].LB <= -GRB.INFINITY and bundle["x"][spike].UB >= GRB.INFINITY,
          "Default prices must be unrestricted")
    model.optimize()
    check(model.Status == GRB.OPTIMAL, "Fixed-dispatch IR optimum could not be reproduced")
    close(model.ObjVal, fixed.solver_objective, "Replayed fixed slack optimum")
    for t, variable in bundle["x"].items():
        variable.LB = variable.UB = vectors["bb"][t]
    model.optimize()
    check(model.Status == GRB.OPTIMAL, "BB prices fail to support the saved centralized dispatch")
    close(model.ObjVal, (-members.gain_vs_R_DKK).clip(lower=0).sum(),
          "BB prices' fixed-dispatch losses")
    for variable in bundle["x"].values():
        variable.LB, variable.UB = -GRB.INFINITY, GRB.INFINITY
    # Minimize the spike hour over prices supporting the same physical schedule.
    # A finite search box around the saved price leaves the witness problem bounded.
    bundle["x"][spike].LB = vectors["bb"][spike] - 25
    bundle["x"][spike].UB = vectors["bb"][spike]
    model.setObjective(bundle["x"][spike], GRB.MINIMIZE)
    model.optimize()
    check(model.Status == GRB.OPTIMAL, "Alternate BB price witness at the same dispatch")
    check(model.ObjVal < vectors["bb"][spike] - ATOL, "Hour-20 price non-uniqueness")
    witness = pd.DataFrame({
        "hour": prices.index, "central_price": vectors["C"], "cap_only_price": vectors["cap"],
        "saved_bb_price": vectors["bb"],
        "alternate_bb_price": [bundle["x"][t].X for t in range(end)],
        "fixed_dispatch_net_import_kWh": hourly.P_imp.to_numpy() - hourly.P_exp.to_numpy(),
    })
    witness["alternate_bb_total_IR_slack_DKK"] = sum(
        max(0, bundle["phi"][member].getValue() - cost) for member, cost in reference.items()
    )
    return witness


def audit(folder):
    com = load_community()
    c_hours = read(folder, "C_hourly")
    base_discount = com.contract.tariff_discount_ratio
    base_factor = com.contract.capacity_limit_daily_energy_factor
    base = read(folder, "q2_overview").assign(discount=base_discount, cap_factor=base_factor,
                                                cap_kW=c_hours.cap.iloc[0])
    fixed = read(folder, "q2_fixed_dispatch_diagnostic").assign(
        discount=base_discount, cap_factor=base_factor, cap_kW=c_hours.cap.iloc[0])
    beta = read(folder, "q2_sensitivity_beta").assign(cap_factor=base_factor)
    cap = read(folder, "q2_sensitivity_cap_factor")
    reference = read(folder, "C_members").set_index("consumer_id").reference_R_DKK
    batches = [("base", None, base), ("fixed", None, fixed),
               ("discount", "beta", beta), ("cap", "cap_factor", cap)]
    for name, parameter, frame in batches:
        if parameter is not None:
            central = frame.loc[frame.variant.eq("C")].set_index(parameter).DP_cost_DKK
            close(frame.C_cost_DKK, frame[parameter].map(central), f"{name}: matching C cost")
        elif name == "base":
            close(frame.C_cost_DKK, frame.loc[frame.variant.eq("C"), "DP_cost_DKK"].item(),
                  "Base: matching C cost")
        close(frame.R_cost_DKK, reference.sum(), f"{name}: matching R cost")
        for row in frame.itertuples():
            case = folder if parameter is None else folder / "sensitivity" / f"{parameter}_{getattr(row, parameter):g}"
            close(row.cap_kW, c_hours.cap.iloc[0] * row.cap_factor / base_factor, "Q1 cap scaling")
            audit_case(com, case, row, reference)
    base = base.set_index("variant")
    close([base.loc["C", "DP_cost_DKK"], reference.sum(), base.loc["bb", "savings_vs_R_DKK"]],
          [372.16, 398.24, 26.08], "Base costs and savings", atol=0.005)
    for v in ("C", "cap", "bb"):
        h = c_hours if v == "C" else read(folder, f"DP_{v}_hourly")
        close([(h.P_imp - h.cap).abs().le(ATOL).sum(), h.E.sum(), h.cap.iloc[0]],
              [18, 0, 9.39], f"{v}: base cap statistics")
    close(base.loc["bb", ["IR_violations_R", "compensation_DKK"]].astype(float),
          [7, 91.03], "Base BB losses", atol=0.005)
    fixed = fixed.iloc[0]
    fixed_members = read(folder, "DP_fixed_C_members").set_index("consumer_id").loc[reference.index]
    check(fixed.status == "OPTIMAL", "Fixed LP status")
    close(fixed_members.IR_relax_DKK.sum(), fixed.solver_objective, "Fixed LP slack sum")
    close([base.loc["bb_ir", "solver_bound"], base.loc["bb_ir_relax", "solver_objective"],
           base.loc["bb_ir_relax", "solver_bound"], base.loc["bb_ir_relax", "mip_gap"]],
          [base.loc["C", "DP_cost_DKK"], fixed.solver_objective, 0, 1],
          "Base strict/relaxed solver diagnostics")
    check(base.loc["bb_ir_relax", "status"] == "TIME_LIMIT", "Base relaxed incumbent status")
    close(fixed.solver_objective, 89.116749, "Fixed LP certified optimum")
    cross = read(folder, "q2_q1_crosscheck")
    close(cross[["abs_error_R_DKK", "abs_error_I_DKK", "abs_error_C_DKK"]], 0, "Q1 cross-check")
    close(cross.Q1_C_binding_hours, cross.Q2_C_binding_hours, "Q1 cap binding cross-check")
    expected = {"discount": ["infeasible"] * 2 + ["unresolved"] * 5,
                "cap": ["infeasible"] * 3 + ["unresolved", "feasible"]}
    for name, parameter, frame in batches[2:]:
        strict = frame.loc[frame.variant.eq("bb_ir")].sort_values(parameter)
        check(strict.feasibility.tolist() == expected[name], f"{name}: strict classifications")
        for variant in ("C", "cap", "bb", "bb_ir"):
            subset = frame.loc[frame.variant.eq(variant)].sort_values(parameter)
            close(subset[parameter], strict[parameter], f"{name}/{variant}: tested settings")
    close(beta.discount, beta.beta, "Discount sweep contract")
    close(cap.discount, 0.75, "Cap sweep contract")
    beta_cost = beta.pivot(index="beta", columns="variant", values="savings_vs_R_DKK")
    close(beta_cost["cap"], beta_cost["C"], "Discount: cap-only savings")
    close(beta_cost["bb"], beta_cost["C"], "Discount: budget-balanced savings")
    check(beta_cost["C"].is_monotonic_increasing, "Discount: savings trend")
    close(beta_cost["C"].iloc[[0, -1]], [-43.78, 50.94], "Discount: savings endpoints", atol=0.005)
    strict_optimal = cap.loc[cap.variant.eq("bb_ir") & cap.has_solution]
    check(strict_optimal.status.eq("OPTIMAL").all(), "Cap: strict optimum certification")
    close(strict_optimal.efficiency_loss_DKK, 0, "Cap: strict optimal cost above C")
    attempts = read(folder, "q2_tight_cap_attempts")
    for factor, group in attempts.groupby("cap_factor"):
        row = cap.loc[cap.cap_factor.eq(factor) & cap.variant.eq("bb")].iloc[0]
        close([row.solver_objective, row.solver_bound, row.runtime_s],
              [group.solver_objective.min(), group.solver_bound.max(), group.runtime_s.sum()],
              f"{factor}: tight cap combined diagnostics")
    witness = replay_base(com, folder, c_hours, read(folder, "DP_bb_members")
                                  .set_index("consumer_id"), fixed, fixed_members)

    # Tables and figures are built by the normal exporters from the audited source data.
    redraw_figures(com, folder)
    write_tables(folder)
    latex = (folder / "q2_results_tables.tex").read_text()
    for variant, name in (("cap", "DP"), ("bb", "DP+BB")):
        row = base.loc[variant]
        expected = " & ".join([name, number(row.DP_cost_DKK), number(row.efficiency_loss_DKK),
                               number(row.budget_surplus_DKK), number(row.IR_violations_R, 0),
                               number(row.compensation_DKK)])
        check(expected in latex, f"{variant}: base LaTeX row differs from CSV")
    gains = read(folder, "q2_member_gains").set_index("consumer_id")
    for variant in ("cap", "bb", "bb_ir_relax"):
        source = read(folder, f"DP_{variant}_members").set_index("consumer_id").loc[gains.index]
        close(gains[variant], source.gain_vs_R_DKK, f"{variant}: plotted gains")
        total = base.loc[variant, "compensation_DKK"]
        displayed = (-gains[variant].round(2)).clip(lower=0).sum()
        check(abs(displayed - total) <= 0.005 * base.loc[variant, "IR_violations_R"] + ATOL * len(gains),
              f"{variant}: rounding reconciliation with the saved total")
    prices = read(folder, "q2_hourly_price_comparison")
    for variant in ("C", "cap", "bb"):
        source = read(folder, "C_hourly" if variant == "C" else f"DP_{variant}_hourly")
        close(prices[variant], source["lambda" if variant == "C" else "x"], f"{variant}: plotted prices")
    for figure in ("hourly_price_comparison", "member_gains_slide"):
        check((folder / "figures" / f"fig_q2_{figure}.pdf").read_bytes().startswith(b"%PDF-"),
              f"Missing generated PDF for {figure}")
    witness.to_csv(folder / "q2_bb_price_witness.csv", index=False)
    print(f"PASS: {sum(len(frame) for _, _, frame in batches)} cases, four price vectors, fixed LP, base tables, and two base PDFs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=Path("results/base/d1/Q2"))
    audit(parser.parse_args().folder)
