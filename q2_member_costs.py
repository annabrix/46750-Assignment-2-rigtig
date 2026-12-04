"""Reproduce the base-day Q2 member cost, dispatch and KKT diagnostics."""

from pathlib import Path

import numpy as np
import pandas as pd
from q2_main import FIGURE_STYLE, PAGE_WIDTH, REFERENCE, save_figure

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from q2_audit import check, close, read
from src.q2_report_pricing import GRB, best_response
from src.data_loader import load_community
from src.model import FlexibleConsumerModel

TOL = 1e-5
FAMILIES = ("load", "q", "pv", "charge", "discharge", "soc")
FOLDER = Path(__file__).resolve().parent / "results/base/d1/Q2"
VARIANTS = ("cap", "bb")


def witness_kkt(member, prices, dispatch):
    """Certify the common physical schedule using an independent LP dual."""
    response = best_response(member, prices)
    model = response["model"]
    primal = model.getVars()
    point = np.array([dispatch[v.VarName] for v in primal])
    matrix = model.getA()
    constraints = model.getConstrs()
    duals = np.array(model.Pi)
    activity = matrix @ point
    rhs = np.array(model.RHS)
    sense = np.array(model.Sense)
    residual = rhs - activity
    signed_slack = np.where(sense == ">", -residual, residual)
    inequality = sense != "="
    violation = max(np.abs(residual[~inequality]).max(), -signed_slack[inequality].min(), 0)
    gradient = np.array(model.Obj) - matrix.T @ duals
    close(gradient, model.RC, "Reduced cost / stationarity")
    bound_slack_products, stationarity = [], []
    diagnostics = []
    for c, slack, dual in zip(constraints, signed_slack, duals):
        if c.Sense == "=":
            row_type, multiplier = "equality", dual
        else:
            row_type = "lower" if c.Sense == ">" else "upper"
            multiplier = dual if c.Sense == ">" else -dual
            check(multiplier >= -TOL, f"Dual sign: {c.ConstrName}")
        diagnostics.append(dict(constraint=c.ConstrName, kind=row_type, rhs=c.RHS, slack=slack,
                                multiplier=multiplier, active=abs(slack) <= TOL,
                                positive_multiplier=row_type != "equality" and multiplier > TOL))
    for v, value, rc in zip(primal, point, gradient):
        station = rc
        for kind, bound, sign in (("lower", v.LB, 1), ("upper", v.UB, -1)):
            if np.isfinite(bound) and abs(bound) < GRB.INFINITY:
                slack = sign * (value - bound)
                multiplier = max(0, sign * rc)
                violation = max(violation, -slack)
                station -= sign * multiplier
                bound_slack_products.append(slack * multiplier)
                diagnostics.append(dict(constraint=v.VarName, kind=kind, rhs=bound, slack=slack,
                                        multiplier=multiplier, active=abs(slack) <= TOL,
                                        positive_multiplier=multiplier > TOL))
            else:
                check(sign * rc <= TOL, f"Reduced cost without supporting bound: {v.VarName}")
        stationarity.append(abs(station))
    station = max(stationarity)
    comp = max(np.abs(signed_slack[inequality] * duals[inequality]).max(),
               np.abs(bound_slack_products).max())
    close([violation, comp, station, np.array(model.Obj) @ point - response["cost"]], 0,
          f"{member.consumer_id}: witness KKT and best response")
    return response, diagnostics, violation, comp, station


def physical_ranges(response, dispatch, member):
    """Bound unexported schedules conditional on saved load, exchange and physical cost."""
    model, block = response["model"], response["block"]
    for family in ("q", "load"):
        for v in block["v"][family].values():
            v.LB = v.UB = dispatch[v.VarName]
    physical = block["D"]
    value = sum(physical.getCoeff(k) * dispatch[physical.getVar(k).VarName]
                for k in range(physical.size()))
    model.addConstr(physical == value)
    maxima = {}
    for family in FAMILIES:
        width = 0.0
        if family not in ("load", "q"):
            for v in block["v"].get(family, {}).values():
                endpoints = []
                for sense in (GRB.MINIMIZE, GRB.MAXIMIZE):
                    model.setObjective(v, sense)
                    model.optimize()
                    check(model.Status == GRB.OPTIMAL, f"{member.consumer_id}: physical range {family}")
                    endpoints.append(v.X)
                width = max(width, endpoints[1] - endpoints[0])
        maxima[f"{family}_max_compatible_difference_kWh"] = width
    return maxima


def draw_decomposition(table, folder):
    selected = table.loc[table.variant.eq("bb")]
    selected = pd.concat([selected.loc[selected.IR_violation],
                          selected.loc[selected.consumer_id.eq("C1_B")]])
    rows = np.arange(len(selected))
    components = [
        ("price_effect_DKK", "Price effect", "#a14c00"),
        ("dispatch_effect_DKK", "Dispatch effect", "#00777f"),
        ("operating_effect_DKK", "Operating-cost effect", "#64488e"),
    ]
    with plt.rc_context(FIGURE_STYLE):
        fig, ax = plt.subplots(figsize=(PAGE_WIDTH, 4.1))
        fig.subplots_adjust(left=0.16, right=0.97, top=0.71, bottom=0.18)
        fig.text(0.025, 0.955, "Dispatch savings offset the price effect for C1_B",
                 fontsize=12, weight="bold", va="top")
        fig.text(0.025, 0.89, "DP + BB versus the no-contract reference R",
                 color=REFERENCE, va="top")
        positive, negative = np.zeros(len(rows)), np.zeros(len(rows))
        handles = []
        for field, label, color in components:
            data = -selected[field].to_numpy()
            ax.barh(rows, data, left=np.where(data >= 0, positive, negative), color=color, height=0.59)
            positive += data.clip(min=0)
            negative += data.clip(max=0)
            handles.append(Patch(color=color, label=label))
        ax.scatter(-selected.total_change_DKK, rows, marker="D", s=32, c="#16191d",
                   edgecolors="white", linewidths=0.5, zorder=4)
        handles.append(Line2D([], [], linestyle="none", marker="D", color="#16191d", label="Net gain"))
        ax.legend(handles=handles, frameon=False, loc="lower center",
                  bbox_to_anchor=(0.5, 1.02), ncol=4, handlelength=1, columnspacing=0.9)
        ax.axvline(0, color=REFERENCE, lw=0.8)
        ax.grid(axis="x")
        ax.set(yticks=rows, yticklabels=selected.consumer_id, ylim=(len(rows)-0.5, -0.5),
               xlabel="Member gain relative to R (DKK/day)  ·  Negative values are losses")
        save_figure(fig, folder / "figures", "fig_q2_member_cost_decomposition")


def run(folder=FOLDER):
    com = load_community()
    dispatch = read(folder, "C_dispatch").set_index("variable").value.to_dict()
    overview = read(folder, "q2_overview").set_index("variant")
    hourly = {v: read(folder, f"DP_{v}_hourly").sort_values("hour") for v in VARIANTS}
    members = {v: read(folder, f"DP_{v}_members").set_index("consumer_id") for v in VARIANTS}
    table, payments, diagnostics, comparisons = [], [], [], []
    hours = np.arange(24)
    for d in com.members:
        i = d.consumer_id
        reference = FlexibleConsumerModel(d).build().solve()
        R = reference.hourly
        ref_bill = ((d.energy_price + d.import_tariff) * R["import"]
                    - (d.energy_price - d.export_tariff) * R["export"]).to_numpy()
        ref_cost = (d.linear_disutility * (R.dev_up + R.dev_dn) + d.pv_marginal_cost * R.pv).to_numpy()
        ref_q = (R["import"] - R["export"]).to_numpy()
        close((ref_bill + ref_cost).sum(), reference.objective, f"{i}: R bill")
        for variant in VARIANTS:
            saved = members[variant].loc[i]
            prices = hourly[variant].x.to_numpy()
            close(hourly[variant].hour, hours, f"{variant}: hourly indices")
            response, rows, primal, comp, station = witness_kkt(d, prices, dispatch)
            block = response["block"]
            physical = {family: np.array([dispatch[v.VarName] for v in block["v"][family].values()])
                        if family in block["v"] else np.zeros(len(hours)) for family in FAMILIES}
            for family in ("load", "q"):
                close(physical[family], [saved[f"{family}_{t}"] for t in hours],
                      f"{variant}/{i}: {family} matches common schedule")
            disutility = d.linear_disutility * np.abs(physical["load"] - d.reference_load)
            pv_cost = d.pv_marginal_cost * physical["pv"]
            costs = disutility + pv_cost
            dp_bill = prices * physical["q"]
            close([reference.objective, dp_bill.sum(), costs.sum(), response["cost"]],
                  [saved.reference_R_DKK, saved.payment_DKK, saved.physical_cost_DKK, saved.cost_DKK],
                  f"{variant}/{i}: reconciliation with saved settlement")
            price = prices * ref_q - ref_bill
            schedule = prices * (physical["q"] - ref_q)
            operating = costs - ref_cost
            total = (price + schedule + operating).sum()
            close(total, -saved.gain_vs_R_DKK, f"{variant}/{i}: decomposition")
            labels = {(False, False): "No assets", (False, True): "Battery only",
                      (True, False): "PV only", (True, True): "PV + battery"}
            metadata = dict(variant=variant, consumer_id=i, assets=labels[d.has_pv, d.has_battery],
                            disutility_DKK_per_kWh=d.linear_disutility)
            table.append(dict(**metadata, reference_bill_DKK=ref_bill.sum(),
                              reference_operating_DKK=ref_cost.sum(), DP_payment_DKK=dp_bill.sum(),
                              DP_operating_DKK=costs.sum(), DP_disutility_DKK=disutility.sum(),
                              DP_PV_cost_DKK=pv_cost.sum(),
                              reference_PV_cost_DKK=d.pv_marginal_cost * R.pv.sum(),
                              payment_change_DKK=(dp_bill-ref_bill).sum(),
                              price_effect_DKK=price.sum(), dispatch_effect_DKK=schedule.sum(),
                              operating_effect_DKK=operating.sum(), total_change_DKK=total,
                              IR_violation=total > TOL))
            payments.append(pd.DataFrame(dict(**metadata, hour=hours + 1, price_DKK_per_kWh=prices,
                reference_import_kWh=R["import"].to_numpy(), reference_export_kWh=R["export"].to_numpy(),
                reference_net_kWh=ref_q, reference_payment_DKK=ref_bill, DP_payment_DKK=dp_bill,
                payment_change_DKK=dp_bill-ref_bill, reference_load_kWh=R.load.to_numpy(),
                price_effect_DKK=price, dispatch_effect_DKK=schedule, operating_effect_DKK=operating,
                **{f"DP_{key}_kWh": val for key, val in physical.items()})))
            omega = block["c"]["daily_min"].Pi
            interior = ((physical["load"] > d.load_lower_kWh + TOL)
                        & (physical["load"] < d.load_upper_kWh - TOL))
            check((np.abs(prices[interior] - omega) <= d.linear_disutility + TOL).all(),
                  f"{variant}/{i}: interior load band")
            diagnostics.extend(dict(**metadata, omega_DKK_per_kWh=omega,
                                    max_primal_violation=primal, max_complementarity=comp,
                                    max_stationarity=station, **row)
                               for row in rows)
            if variant == "bb":
                comparisons.append(dict(consumer_id=i, **physical_ranges(response, dispatch, d)))
        cap, bb = (members[v].loc[i] for v in VARIANTS)
        settlement = (hourly["bb"].x.to_numpy() - hourly["cap"].x.to_numpy()) @ physical["q"]
        close(bb.cost_DKK - cap.cost_DKK, settlement, f"{i}: settlement-only change")
        for key in ("load", "q"):
            comparisons[-1][f"{key}_max_observed_difference_kWh"] = max(
                abs(bb[f"{key}_{t}"] - cap[f"{key}_{t}"]) for t in hours)
        comparisons[-1]["BB_minus_cap_cost_DKK"] = bb.cost_DKK - cap.cost_DKK
        comparisons[-1]["settlement_price_effect_DKK"] = settlement

    frame = pd.DataFrame(table)
    time = pd.concat(payments, ignore_index=True)
    for variant, data in frame.groupby("variant"):
        summary = overview.loc[variant]
        close([data.IR_violation.sum(), data.total_change_DKK.clip(lower=0).sum(),
               -data.total_change_DKK.sum()],
              [summary.IR_violations_R, summary.compensation_DKK,
               summary.savings_vs_R_DKK-summary.budget_surplus_DKK], f"{variant}: IR and welfare")
        h = hourly[variant]
        subset = time.loc[time.variant.eq(variant)]
        close(subset.groupby("hour").DP_q_kWh.sum(), h.P_imp - h.P_exp, f"{variant}: meter")
        bill = (h.discounted_import_price @ h.P_imp - h.discounted_export_price @ h.P_exp
                + com.contract.penalty_DKK_per_kWh * h.E.sum())
        close(data.DP_payment_DKK.sum() - bill, summary.budget_surplus_DKK, f"{variant}: budget")
        close(bill + data.DP_operating_DKK.sum(), summary.DP_cost_DKK, f"{variant}: welfare")
        if variant == "bb":
            close(data.DP_payment_DKK.sum() - bill, 0, "Exact budget balance")
    high = time.groupby("variant").price_DKK_per_kWh.transform("max")
    high_hours = time.loc[(time.price_DKK_per_kWh >= 3.4) | np.isclose(time.price_DKK_per_kWh, high)]
    for variant, data in frame.groupby("variant"):
        data.to_csv(folder / f"q2_cost_decomposition_{variant}.csv", index=False)
    bb = frame.loc[frame.variant.eq("bb")]
    focus = bb.loc[bb.IR_violation | bb.consumer_id.isin(["C1_B", "C1_PV", "C1_PVB"])]
    for name, data in (("cost_decomposition", frame), ("member_cost_comparison", focus), ("hourly_member_payments", time),
                       ("member_kkt", pd.DataFrame(diagnostics)),
                       ("member_dispatch_comparison", pd.DataFrame(comparisons)),
                       ("high_price_exposure", high_hours)):
        data.to_csv(folder / f"q2_{name}.csv", index=False)
    draw_decomposition(frame, folder)
    print("Validated 32 member settlements, common dispatch, KKT, exact decomposition and budget.")


if __name__ == "__main__":
    run()
