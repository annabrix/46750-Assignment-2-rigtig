"""Render paste-ready LaTeX tables from the saved Question 2 summary CSVs."""

import argparse
from pathlib import Path

import pandas as pd


VARIANTS = {
    "C": "C",
    "cap": "DP",
    "bb": "DP+BB",
    "bb_ir": "DP+BB+IR",
    "bb_ir_relax": "Relaxed IR",
}
def number(value, digits=2):
    if pd.isna(value):
        return "--"
    if value == float("inf"):
        return r"$\infty$"
    if value == float("-inf"):
        return r"$-\infty$"
    return f"{0 if abs(value) < 0.5 * 10**-digits else value:.{digits}f}"


def table(columns, headers, rows, caption, label):
    return "\n".join([
        r"\begin{table}[htbp]",
        r"\centering",
        rf"\caption{{{caption}}}",
        rf"\label{{tab:{label}}}",
        r"\small",
        r"\setlength{\tabcolsep}{3pt}",
        rf"\begin{{tabular}}{{{columns}}}",
        r"\toprule",
        " & ".join(headers) + r" \\",
        r"\midrule",
        *(" & ".join(row) + r" \\" for row in rows),
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ])


def status_label(row):
    if row.status == "INFEASIBLE":
        return "Analytical inf." if "Central cost" in str(row.proof) else "Infeasible"
    if row.status == "TIME_LIMIT":
        return "Limit (inc.)" if row.has_solution else "Limit (no inc.)"
    return row.status.capitalize().replace("_", " ")


def write_tables(folder):
    base = pd.read_csv(folder / "q2_overview.csv", float_precision="round_trip")
    fixed = pd.read_csv(folder / "q2_fixed_dispatch_diagnostic.csv").iloc[0]
    fixed_members = pd.read_csv(folder / "DP_fixed_C_members.csv")
    base_rows = [
        [VARIANTS[r.variant], number(r.DP_cost_DKK), number(r.efficiency_loss_DKK),
         number(r.budget_surplus_DKK), number(r.IR_violations_R, 0),
         number(r.compensation_DKK), status_label(r)]
        for r in base.loc[base.variant.isin(("cap", "bb", "bb_ir"))].itertuples()
    ]
    sections = [
        r"% Requires \usepackage{booktabs}. Table numbers follow the surrounding report.",
        "% Q2 Table 6",
        table("lrrrrrl", ["Model", "Cost", "Eff. loss", "Surplus", "IR count", "IR loss", "Status"],
              base_rows, "Base-case dynamic pricing. Monetary entries are in DKK/day. "
              "IR counts gains below $-10^{-5}$ DKK/day. The strict run reached the 60 s limit "
              "with no incumbent; its cost bound was 372.16 DKK/day.", "q2-base"),
        "% Additional supporting-price LP table",
        table("lr", ["Member", "IR slack (DKK/day)"],
              [(r.consumer_id.replace("_", r"\_"), number(r.IR_relax_DKK, 6))
               for r in fixed_members.itertuples() if r.IR_relax_DKK > 1e-5]
              + [(r"\textbf{Total}", number(fixed.solver_objective, 6))],
              "Fixed-C supporting-price LP, Gurobi status Optimal. The certificate applies "
              "to the saved centralized physical dispatch.", "q2-fixed"),
    ]
    (folder / "q2_results_tables.tex").write_text("\n\n".join(sections) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=Path("results/base/d1/Q2"))
    write_tables(parser.parse_args().folder)
