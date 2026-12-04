"""Audit the saved Q2 sensitivity runs and generate the tables-only report section."""

from itertools import groupby
from pathlib import Path

import pandas as pd

from q2_audit import ATOL, IR_TOL, audit_case, check, close, read
from q2_tables import number, table
from src.data_loader import load_community

FOLDER = Path(__file__).resolve().parent / "results/base/d1/Q2"
MODELS = ("C", "cap", "bb", "bb_ir")


def status(row):
    return {
        "OPTIMAL": "OPT",
        "INFEASIBLE": "IF",
        "TIME_LIMIT": "TL-F" if row.has_solution else "TL-N",
    }.get(row.status, "NA")


def audit_sweep(folder, com, reference, axis, frame):
    results, settlements, errors = [], [], []
    check(not frame.duplicated([axis, "variant"]).any(), "Duplicate sensitivity runs")
    for value, case in frame.groupby(axis, sort=True):
        check(set(MODELS).issubset(case.variant), f"Missing required variants at {axis}={value}")
        central = case.loc[case.variant.eq("C"), "DP_cost_DKK"].item()
        cap_factor = value if axis == "cap_factor" else com.contract.capacity_limit_daily_energy_factor
        discount = value if axis == "beta" else 0.75
        close(case.discount, discount, f"{axis}={value}: discount")
        close(case.cap_kW, com.contract.capacity_limit_kW[0] * cap_factor
              / com.contract.capacity_limit_daily_energy_factor, f"{axis}={value}: cap")
        close(case.C_cost_DKK, central, f"{axis}={value}: centralized benchmark")
        close(case.R_cost_DKK, reference.sum(), f"{axis}={value}: reference benchmark")
        for row in case.itertuples(index=False):
            path = folder / "sensitivity" / f"{axis}_{value:g}"
            meta = dict(sweep=axis, setting=value, source_case=path.name, variant=row.variant)
            output = dict(**row._asdict(), solver_status_code=status(row), source_case=path.name,
                          contract_cap_factor=cap_factor)
            saved = audit_case(com, path, row, reference)
            if saved is not None:
                hours, members = saved
                prices = hours["lambda" if row.variant == "C" else "x"].to_numpy()
                net = members[[f"q_{int(t)}" for t in hours.hour]].to_numpy()
                payments = net @ prices
                gain = reference - members.cost_DKK
                lost, won = gain.lt(-IR_TOL), gain.gt(IR_TOL)
                losses = (-gain).clip(lower=0)
                gains = gain.clip(lower=0)
                exceedance = (hours.P_imp - hours.cap).clip(lower=0)
                bill = (hours.discounted_import_price @ hours.P_imp
                        - hours.discounted_export_price @ hours.P_exp
                        + com.contract.penalty_DKK_per_kWh * exceedance.sum())
                operating = (members.cost_DKK - payments if row.variant == "C"
                             else members.physical_cost_DKK)
                cost = bill + operating.sum()
                surplus = payments.sum() - bill
                error = gain.sum() - (reference.sum() - cost - surplus)
                close(error, 0, f"{path.name}/{row.variant}: aggregate gain")
                close(gains.sum() - losses.sum(), gain.sum(), "Positive gains less losses")
                output.update(verified_grid_bill_DKK=bill, verified_operating_cost_DKK=operating.sum(),
                              verified_community_cost_DKK=cost, verified_savings_DKK=reference.sum()-cost,
                              verified_efficiency_loss_DKK=cost-central, verified_budget_residual_DKK=surplus,
                              verified_IR_count=int(lost.sum()), verified_IR_loss_DKK=losses.sum(),
                              gaining_members=int(won.sum()), total_positive_gains_DKK=gains.sum(),
                              net_member_gain_DKK=gain.sum(), disadvantaged_ids=",".join(gain.index[lost]),
                              benefiting_ids=",".join(gain.index[won]), verified_peak_import_kW=hours.P_imp.max(),
                              verified_exceedance_kWh=exceedance.sum(),
                              hours_at_cap=int((hours.P_imp-hours.cap).abs().le(ATOL).sum()),
                              binding_soft_cap_hours=int((hours.P_imp-exceedance-hours.cap).abs().le(ATOL).sum()))
                errors.append(dict(**meta, cost_error_DKK=cost-row.DP_cost_DKK,
                                   loss_error_DKK=losses.sum()-row.compensation_DKK,
                                   surplus_error_DKK=surplus-row.budget_surplus_DKK,
                                   efficiency_error_DKK=cost-central-row.efficiency_loss_DKK,
                                   aggregate_gain_error_DKK=error))
                settlements.append(pd.DataFrame(dict(**meta, consumer_id=gain.index,
                    reference_cost_DKK=reference, member_cost_DKK=members.cost_DKK,
                    internal_payment_DKK=payments, gain_DKK=gain, loss_DKK=losses,
                    positive_gain_DKK=gains, disadvantaged=lost, benefiting=won)).reset_index(drop=True))
            results.append(output)
    return pd.DataFrame(results), pd.concat(settlements, ignore_index=True), pd.DataFrame(errors)


MONEY = r"\shortstack{%s\\{\scriptsize DKK/day}}"
STATUS_NOTE = ("OPT denotes a certified optimum; IF denotes analytical infeasibility in this sweep; "
               "TL-F denotes a time limit with a feasible incumbent; TL-N denotes a time limit without "
               "an incumbent; NA denotes unavailable or unattempted results. "
               "IR losses and counts are relative to the no-contract reference. Listed members are worse off in the saved BB settlement. Asset suffixes apply to each ID in a range.")


def disadvantaged_members(row):
    """Group consecutive consumer IDs with the same asset suffix."""
    if not row.has_solution:
        return "--"
    members = row.disadvantaged_ids.split(",") if row.disadvantaged_ids else []
    check(len(members) == row.verified_IR_count, "Disadvantaged IDs must match the BB count")
    if not members:
        return "None"
    labels = []
    for suffix in ("", "B", "PV", "PVB"):
        numbers = sorted(int(m.partition("_")[0][1:]) for m in members
                         if m.partition("_")[2] == suffix)
        for _, run in groupby(enumerate(numbers), key=lambda pair: pair[1] - pair[0]):
            indices = [value for _, value in run]
            start = f"C{indices[0]}"
            labels.append(start if len(indices) == 1 else f"{start}--C{indices[-1]}")
            if suffix:
                labels[-1] += r"\_" + suffix
    return ", ".join(labels)


def report_tables(discount, cap):
    discount_rows, cap_rows = [], []
    for value, df in discount.groupby("beta"):
        c, dp, bb, strict = (df.set_index("variant").loc[v] for v in MODELS)
        discount_rows.append([f"{value:.3f}", number(c.verified_community_cost_DKK),
                              number(c.verified_savings_DKK), number(dp.verified_efficiency_loss_DKK),
                              number(bb.verified_efficiency_loss_DKK), number(dp.verified_IR_count, 0),
                              number(bb.verified_IR_count, 0), number(bb.verified_IR_loss_DKK),
                              strict.solver_status_code, disadvantaged_members(bb)])
    for value, df in cap.groupby("cap_factor"):
        c, dp, bb, strict = (df.set_index("variant").loc[v] for v in MODELS)
        flag = r"${}^{\dagger}$" if bb.solver_status_code == "TL-F" else ""
        cap_rows.append([f"{value:.1f}", number(c.cap_kW), number(c.verified_community_cost_DKK),
                         number(c.verified_savings_DKK), number(dp.verified_efficiency_loss_DKK),
                         number(bb.verified_efficiency_loss_DKK)+flag, number(bb.verified_IR_count, 0)+flag,
                         number(bb.verified_IR_loss_DKK)+flag, strict.solver_status_code, disadvantaged_members(bb)])
    tight = cap.loc[cap.variant.eq("bb") & cap.cap_factor.isin([0.9, 1.0])]
    a = table(r"@{}rrrrrrrrcp{0.25\linewidth}@{}",
              [r"$\beta^{\mathrm{DSO}}$", MONEY % r"$C^{\mathcal C}$", MONEY % r"$S^{\mathcal C}$",
               MONEY % r"$\Delta C^{\mathcal{DP}}$", MONEY % r"$\Delta C^{\mathrm{BB}}$",
               r"$N_{\mathrm{IR}}^{\mathcal{DP}}$", r"$N_{\mathrm{IR}}^{\mathrm{BB}}$",
               MONEY % r"$L_{\mathrm{IR}}^{\mathrm{BB}}$", r"\shortstack{Strict\\BB+IR}", "Members worse off under BB"],
              discount_rows, r"Tariff-discount sensitivity at $f=1.3$. C, cap-only DP and DP+BB are OPT throughout. "
              + STATUS_NOTE, "Q2_sensitivity")
    b = table(r"@{}rrrrrrrrcp{0.25\linewidth}@{}",
              [r"$f$", "Cap (kW)", MONEY % r"$C^{\mathcal C}$", MONEY % r"$S^{\mathcal C}$",
               MONEY % r"$\Delta C^{\mathcal{DP}}$", MONEY % r"$\Delta C^{\mathrm{BB}}$",
               r"$N_{\mathrm{IR}}^{\mathrm{BB}}$", MONEY % r"$L_{\mathrm{IR}}^{\mathrm{BB}}$",
               r"\shortstack{Strict\\BB+IR}", "Members worse off under BB"],
              cap_rows, r"Import-cap sensitivity at $\beta^{\mathrm{DSO}}=0.75$. C and cap-only DP are OPT throughout. "
              r"$^{\dagger}$ marks results from a TL-F BB incumbent; all other BB results are OPT. "
              "The member lists at the two tightest caps also use the TL-F incumbents. Status codes and ranges follow Table~" + r"\ref{tab:Q2_sensitivity}." , "Q2_cap_Q1_benchmark")
    c = table("rrrrrrrc",
              [r"$f$", MONEY % "Incumbent", MONEY % "Bound", r"Gap (\%)",
               MONEY % r"$\Delta C^{\mathrm{BB}}$", MONEY % r"$\Delta C$ lower bound",
               "Runtime (s)", "Status"],
              [[f"{r.cap_factor:.1f}", number(r.solver_objective), number(r.solver_bound),
                number(100*r.mip_gap), number(r.verified_efficiency_loss_DKK),
                number(max(0, r.solver_bound-r.C_cost_DKK)), number(r.runtime_s), r.solver_status_code]
               for r in tight.itertuples()],
              "Tight-cap DP+BB solver diagnostics. Each row combines the best incumbent and strongest bound "
              "from two 60-second searches. Runtimes include supporting solves. TL-F denotes a feasible "
              "incumbent at the time limit. The efficiency-loss lower bound uses the greater of the "
              "solver bound and the centralized cost as a lower bound on BB cost.", "Q2_cap_BB_tight")
    return a, b, c


DISCOUNT_TEXT = r"""
\subsection{Sensitivity to the DSO Tariff Discount and Import Cap}

We vary the DSO tariff discount and the import cap separately, keeping all other inputs fixed. For each case, the centralized model $\mathcal C$ and the pricing variants use the same discounted tariffs and import cap. The discounted import tariff applies to all imports and the exceedance penalty is charged in addition. The no-contract reference cost is $C^{\mathcal R}=398.241694$ DKK/day. For each variant $v$, we define community savings and efficiency loss as
\begin{align}
S^v &= C^{\mathcal R}-C^v, \label{eq:Q2_sensitivity_saving}\\
\Delta C^v &= C^v-C^{\mathcal C}. \label{eq:Q2_sensitivity_efficiency}
\end{align}
Participation is evaluated using $G_i^v=C_i^{\mathcal R}-C_i^v$. A member is counted as worse off when $G_i^v<-10^{-5}$ DKK/day, and total member losses are $\sum_i\max(0,-G_i^v)$.

\subsubsection{Tariff-discount sensitivity}

Table~\ref{tab:Q2_sensitivity} holds the cap factor at $f=1.3$. Cap-only DP and DP+BB attain the centralized optimum at every tested discount, so their community savings coincide with those of $\mathcal C$. Savings rise from a loss of 43.78 DKK/day without a discount to a saving of 50.94 DKK/day at full discount. They first become positive at the tested discount of 0.50. Across the sweep, the number of disadvantaged members under DP+BB falls from ten to six and total losses fall from 104.08 to 49.93 DKK/day. The losses increase slightly from discount 0.50 to 0.625 even though one fewer member loses. Thus, higher savings and fewer disadvantaged members can coincide with larger losses among those still worse off. All four asset-free members lose at every tested discount. The mix of the remaining losses changes: at discount 0.875 three PV-only members lose and all battery-only members gain, whereas at full discount two battery-only members lose and all PV owners gain. The observed distribution depends on the supporting prices selected by the solver.
"""

CAP_TEXT = r"""
With exact budget balance, internal payments cover the grid bill and the sum of member costs equals community cost,
\begin{equation}
\sum_i C_i^{\mathcal{DP}^{BB}} = C^{\mathcal{DP}^{BB}}.
\label{eq:Q2_BB_aggregate_cost}
\end{equation}
Adding individual rationality requires the sum of member costs to be at most $C^{\mathcal R}$. Since centralized dispatch is a lower bound on pricing cost, a necessary condition is
\begin{equation}
C^{\mathcal C}(\beta^{\mathrm{DSO}})\leq C^{\mathcal R}.
\label{eq:Q2_BB_IR_necessary}
\end{equation}
The condition fails at discounts 0 and 0.25, which proves strict BB+IR infeasible there. At the five higher discounts the strict searches ended without an incumbent, leaving feasibility unresolved.

\subsubsection{Import-cap tightness sensitivity}

Table~\ref{tab:Q2_cap_Q1_benchmark} holds the discount at 0.75 and uses the Question 1 cap convention, scaling the stored 9.39 kW base limit by $f/1.3$. Cap-only DP reproduces centralized efficiency across the sweep, including at the tightest caps. DP+BB also attains centralized cost for each tested factor from 1.1 upward. At $f=1.1$ and $1.3$, the budget-balanced outcome still leaves eight and seven members worse off, respectively. These cases show that recovering centralized efficiency can leave a participation problem.

For the cap sweep the necessary condition becomes
\begin{equation}
C^{\mathcal C}(f)\leq C^{\mathcal R}.
\label{eq:Q2_cap_necessary}
\end{equation}
It fails at $f=0.9$, $1.0$, and $1.1$. Strict BB+IR remains unresolved at the base factor of 1.3. At the tested factor 1.5, the saved budget-balanced solution also satisfies individual rationality at the centralized optimum.
"""

TIGHT_TEXT = r"""
Table~\ref{tab:Q2_cap_BB_tight} reports the feasible time-limited DP+BB outcomes for the two tightest caps. Their extra costs of 74.87 and 111.08 DKK/day are upper bounds on the optimal efficiency loss. The best bounds leave the lower bound on that loss at zero within numerical tolerance. The searches therefore leave open whether the tight caps create an unavoidable efficiency cost from imposing budget balance.

When a saved budget-balanced settlement has positive aggregate savings relative to $\mathcal R$, the benefiting members' gains can cover the disadvantaged members' losses through unrestricted, budget-neutral fixed transfers that preserve the hourly incentives. This applies to the saved DP+BB outcomes at tested discounts of 0.50 and above and tested cap factors of 1.3 and above. Where aggregate savings are negative, redistribution alone cannot make every member whole. Fixed transfers and strict participation under hourly prices are separate settlement mechanisms.
"""


def run(folder=FOLDER):
    com = load_community()
    reference = read(folder, "C_members").set_index("consumer_id").reference_R_DKK
    close(reference.sum(), 398.241694, "Reference cost")
    axes = {"beta": [0, .25, .50, .625, .75, .875, 1],
            "cap_factor": [.9, 1, 1.1, 1.3, 1.5]}
    outputs, details, checks = {}, [], []
    for axis, settings in axes.items():
        frame = read(folder, f"q2_sensitivity_{axis}")
        close(sorted(frame[axis].unique()), settings, f"{axis}: settings")
        frame, participants, errors = audit_sweep(folder, com, reference, axis, frame)
        outputs[axis] = frame
        details.append(participants)
        checks.append(errors)
    discount, cap = (outputs[axis] for axis in axes)
    c = discount.loc[discount.variant.eq("C")]
    close(c.verified_savings_DKK.round(2), [-43.78, -21.65, 1.56, 13.73, 26.08, 38.48, 50.94],
          "Discount savings")
    for frame, expected in ((discount, ["IF"]*2+["TL-N"]*5), (cap, ["IF"]*3+["TL-N", "OPT"])):
        check(frame.loc[frame.variant.eq("bb_ir"), "solver_status_code"].tolist() == expected,
              "Strict status classification")
    close(discount.loc[discount.variant.isin(MODELS[:3]), "verified_efficiency_loss_DKK"], 0,
          "Discount efficiency loss")
    close(cap.loc[cap.solver_status_code.eq("OPT"), "verified_efficiency_loss_DKK"], 0,
          "Cap certified efficiency loss")

    crosscheck = read(folder, "q2_q1_crosscheck")
    close(crosscheck[["abs_error_R_DKK", "abs_error_I_DKK", "abs_error_C_DKK"]], 0,
          "Q1 benchmark reconstruction")
    close(crosscheck.Q1_C_binding_hours, crosscheck.Q2_C_binding_hours,
          "Q1/Q2 centralized cap checks")
    attempts = read(folder, "q2_tight_cap_attempts")
    close(sorted(attempts.cap_factor.unique()), [.9, 1], "Tight-cap attempt coverage")
    for f, rows in attempts.groupby("cap_factor"):
        row = cap.loc[cap.cap_factor.eq(f) & cap.variant.eq("bb")].iloc[0]
        check(len(rows) == 2 and rows.main_time_limit_s.eq(60).all()
              and rows.status.eq("TIME_LIMIT").all() and row.solver_status_code == "TL-F",
              f"f={f}: tight-cap attempt metadata")
        close([row.solver_objective, row.solver_bound, row.runtime_s],
              [rows.solver_objective.min(), rows.solver_bound.max(), rows.runtime_s.sum()],
              f"f={f}: tight-cap merged solver results")

    all_members = pd.concat(details, ignore_index=True)
    asset_types = {(False, False): "none", (False, True): "battery only",
                   (True, False): "PV only", (True, True): "PV and battery"}
    assets = {m.consumer_id: asset_types[m.has_pv, m.has_battery] for m in com.members}
    all_members["assets"] = all_members.consumer_id.map(assets)
    breakdown = all_members.groupby(["sweep", "setting", "variant", "assets"], sort=False).agg(
        members=("consumer_id", "size"), disadvantaged_members=("disadvantaged", "sum"),
        benefiting_members=("benefiting", "sum"), total_losses_DKK=("loss_DKK", "sum"),
        total_positive_gains_DKK=("positive_gain_DKK", "sum")).reset_index()
    for axis, frame in outputs.items():
        frame.to_csv(folder / f"q2_sensitivity_{axis}_updated.csv", index=False)
    all_members.to_csv(folder / "q2_sensitivity_member_gains.csv", index=False)
    breakdown.to_csv(folder / "q2_sensitivity_asset_breakdown.csv", index=False)
    errors = pd.concat(checks, ignore_index=True)
    errors.to_csv(folder / "q2_sensitivity_consistency.csv", index=False)
    tables = report_tables(discount, cap)
    preamble = r"% Requires \usepackage{booktabs}."
    (folder / "q2_sensitivity_tables_updated.tex").write_text(
        "\n\n".join((preamble, *tables)) + "\n")
    a, b, c = tables
    (folder / "q2_section_2_5_updated.tex").write_text(
        "\n\n".join((preamble, DISCOUNT_TEXT.strip(), a, CAP_TEXT.strip(), b, c, TIGHT_TEXT.strip())) + "\n")

    print(f"Audited {len(discount)+len(cap)} saved model-case records and {len(all_members)} member settlements.")
    print(errors.filter(like="_error_DKK").abs().max().to_string())


if __name__ == "__main__":
    run()
