"""Reproduce the focused Question 2.4 participation diagnostics."""

import numpy as np
import pandas as pd

from q2_member_costs import FOLDER, witness_kkt
from q2_audit import close, read
from src.data_loader import load_community
from src.model import FlexibleConsumerModel
from q2_main import FIGURE_STYLE, PAGE_WIDTH, REFERENCE, save_figure

import matplotlib.pyplot as plt

FOCUS = ("C4", "C1_B", "C1", "C4_B")


def make_figure(data, folder):
    with plt.rc_context(FIGURE_STYLE):
        fig, axes = plt.subplots(3, 1, sharex=True, figsize=(PAGE_WIDTH, 5.7))
        fig.subplots_adjust(left=0.11, right=0.96, top=0.83, bottom=0.13, hspace=0.58)
        fig.suptitle("C1_B buys less at hour 12 and exports at hour 20",
                     x=0.025, ha="left", fontsize=12, weight="bold")
        fig.text(0.025, 0.912, "Solid: DP + BB · Dashed: no-contract R · C4’s two schedules coincide",
                 color=REFERENCE, fontsize=9)
        for ax, title in zip(axes, ("Net electricity exchange (kWh) · Negative values are exports",
                                    "C1_B battery operation (kWh) · Discharge is negative",
                                    "C1_B state of charge at end of hour (kWh)")):
            ax.set_title(title, loc="left")
            ax.axvspan(9.5, 14.5, color="#f0f1f2", zorder=0)
            ax.axvspan(19.5, 20.5, color="#f0f1f2", zorder=0)
            ax.grid(axis="y")
        axes[0].axhline(0, color=REFERENCE, lw=0.7)
        axes[1].axhline(0, color=REFERENCE, lw=0.7)
        for member, color in (("C4", "#a14c00"), ("C1_B", "#00777f")):
            frame = data.loc[data.consumer_id.eq(member)]
            axes[0].step(frame.hour, frame.reference_net_kWh, where="mid", ls="--", color=color, lw=1.1)
            axes[0].step(frame.hour, frame.DP_q_kWh, where="mid", color=color, label=member)
        axes[0].legend(frameon=False, loc="upper left", ncol=2)
        frame = data.loc[data.consumer_id.eq("C1_B")]
        for ax, dp, ref in ((axes[1], frame.DP_charge_kWh-frame.DP_discharge_kWh,
                             frame.reference_charge_kWh-frame.reference_discharge_kWh),
                            (axes[2], frame.DP_soc_kWh, frame.reference_soc_kWh)):
            ax.step(frame.hour, dp, where="mid", color="#00777f")
            ax.step(frame.hour, ref, where="mid", color="#00777f", ls="--", lw=1.1)
        axes[-1].set(xlim=(0.5, 24.5), xticks=[1, 4, 8, 12, 16, 20, 24], xlabel="Hour of day")
        fig.text(0.025, 0.025, "Shading marks hours 10–14 (3.41–5.41 DKK/kWh) and hour 20 (15.93 DKK/kWh).",
                 fontsize=9, color=REFERENCE)
        save_figure(fig, folder / "figures", "fig_q2_ir_focused_dispatch")


def run(folder=FOLDER):
    com = load_community()
    dispatch = read(folder, "C_dispatch").set_index("variable").value.to_dict()
    members = read(folder, "DP_bb_members").set_index("consumer_id")
    dp_hours = read(folder, "DP_bb_hourly").sort_values("hour")
    prices = dp_hours.x.to_numpy()
    source = read(folder, "q2_hourly_member_payments")
    source = source.loc[source.variant.eq("bb")]
    frames, summary = [], []
    for name in FOCUS:
        d = next(member for member in com.members if member.consumer_id == name)
        reference = FlexibleConsumerModel(d).build().solve()
        replay, diagnostics, primal, comp, station = witness_kkt(d, prices, dispatch)
        saved = members.loc[name]
        frame = source.loc[source.consumer_id.eq(name)].sort_values("hour").copy()
        frame = frame.drop(columns=["variant", "price_effect_DKK", "dispatch_effect_DKK", "operating_effect_DKK"])
        close(frame.price_DKK_per_kWh, prices, "Saved DP prices")
        R = reference.hourly
        ref_q = (R["import"] - R["export"]).to_numpy()
        close(ref_q, frame.reference_net_kWh, "Reference net exchange")
        close(R.load, frame.reference_load_kWh, "Reference load")
        close(reference.objective, saved.reference_R_DKK, "Reference objective")
        close(replay["cost"], saved.cost_DKK, "Saved schedule optimality")
        for family, column in (("load", "DP_load_kWh"), ("q", "DP_q_kWh")):
            close(frame[column], [saved[f"{family}_{t}"] for t in range(24)], "Saved schedule")
        frame["preferred_load_kWh"] = d.reference_load
        frame["load_lower_kWh"], frame["load_upper_kWh"] = d.load_lower_kWh, d.load_upper_kWh
        frame["reference_load_lower_active"] = np.abs(R.load.to_numpy() - d.load_lower_kWh) <= 1e-5
        frame["reference_load_upper_active"] = np.abs(R.load.to_numpy() - d.load_upper_kWh) <= 1e-5
        for sign, ref_col in (("up", "dev_up"), ("down", "dev_dn")):
            frame[f"reference_dev_{sign}_kWh"] = R[ref_col].to_numpy()
            frame[f"DP_dev_{sign}_kWh"] = [dispatch[v.VarName] for v in replay["block"]["v"][sign].values()]
        for family in ("charge", "discharge", "soc"):
            frame[f"reference_{family}_kWh"] = R[family].to_numpy() if d.has_battery else np.nan
            if not d.has_battery:
                frame[f"DP_{family}_kWh"] = np.nan

        dual = pd.DataFrame(diagnostics).set_index(["constraint", "kind"])
        for label, kind in (("load_lower", "lower"), ("load_upper", "upper"),
                            ("charge", "lower"), ("charge", "upper"),
                            ("discharge", "lower"), ("discharge", "upper"),
                            ("soc", "lower"), ("soc", "upper"),
                            ("soc_balance", "equality")):
            prefix = f"{label}_{kind}" if label in ("charge", "discharge", "soc") else label
            for field in ("active", "multiplier", "positive_multiplier"):
                frame[f"{prefix}_{field}"] = [
                    dual.at[(f"{label}[{name}][{t}]", kind), field]
                    if (f"{label}[{name}][{t}]", kind) in dual.index else None for t in range(24)]
        daily = dual.loc[(f"daily_min[{name}]", "lower")]
        terminal = dual.loc[(f"soc_end[{name}]", "lower")] if d.has_battery else {}
        frame["omega_DKK_per_kWh"] = daily.multiplier
        frame["daily_energy_active"] = daily.active
        frame["terminal_soc_multiplier"] = terminal.get("multiplier", np.nan)
        frame["terminal_soc_active"] = pd.array([terminal.get("active")] * len(frame), dtype="boolean")
        frame["max_stationarity_residual"] = station
        frame["max_complementarity_residual"] = comp
        frame["max_primal_residual"] = primal
        frame["DP_import_kWh"] = frame.DP_q_kWh.clip(lower=0)
        frame["DP_export_kWh"] = (-frame.DP_q_kWh).clip(lower=0)
        frame["expensive_hour"] = frame.price_DKK_per_kWh.ge(3.4)
        ref_bill = ((d.energy_price+d.import_tariff)*R["import"]
                    -(d.energy_price-d.export_tariff)*R["export"]).to_numpy()
        close(frame.DP_payment_DKK, prices*frame.DP_q_kWh, "Hourly internal payment")
        close(frame.reference_payment_DKK, ref_bill, "Hourly reference bill")
        frame["price_gain_DKK"] = ref_bill - prices * ref_q
        frame["dispatch_gain_DKK"] = prices * (ref_q - frame.DP_q_kWh)
        frame["operating_gain_DKK"] = d.linear_disutility * (
            frame.reference_dev_up_kWh + frame.reference_dev_down_kWh
            - frame.DP_dev_up_kWh - frame.DP_dev_down_kWh)
        effects = frame[["price_gain_DKK", "dispatch_gain_DKK", "operating_gain_DKK"]].sum()
        close(effects.sum(), saved.gain_vs_R_DKK, "Gain reconciliation")
        h20 = frame.loc[frame.hour.eq(20)].iloc[0]
        summary.append(dict(consumer_id=name, disutility_DKK_per_kWh=d.linear_disutility,
            omega_DKK_per_kWh=daily.multiplier,
            reference_absolute_shift_kWh=(R.dev_up+R.dev_dn).sum(),
            DP_absolute_shift_kWh=(frame.DP_dev_up_kWh+frame.DP_dev_down_kWh).sum(),
            lower_active_hours=int(frame.load_lower_active.sum()),
            upper_active_hours=int(frame.load_upper_active.sum()),
            lower_positive_multiplier_hours=int(frame.load_lower_positive_multiplier.sum()),
            upper_positive_multiplier_hours=int(frame.load_upper_positive_multiplier.sum()),
            midday_lower_active_hours=int(frame.loc[frame.hour.between(10,14), "load_lower_active"].sum()),
            DP_daily_payment_DKK=saved.payment_DKK, reference_daily_payment_DKK=ref_bill.sum(),
            hour20_DP_payment_DKK=h20.DP_payment_DKK, hour20_reference_payment_DKK=h20.reference_payment_DKK,
            hour20_share_of_signed_DP_payment=h20.DP_payment_DKK/saved.payment_DKK,
            **effects.to_dict(), net_gain_DKK=effects.sum()))
        frames.append(frame)
    data = pd.DataFrame.from_records([record for frame in frames for record in frame.to_dict("records")])
    data.to_csv(folder / "q2_ir_focused_hourly.csv", index=False)
    pd.DataFrame(summary).to_csv(folder / "q2_ir_focused_summary.csv", index=False)
    exposure = source.loc[source.hour.eq(20)].copy()
    exposure["DP_import_kWh"] = exposure.DP_q_kWh.clip(lower=0)
    exposure["DP_export_kWh"] = (-exposure.DP_q_kWh).clip(lower=0)
    exposure["DP_daily_payment_DKK"] = exposure.consumer_id.map(members.payment_DKK)
    exposure["hour20_share_of_signed_DP_payment"] = exposure.DP_payment_DKK / exposure.DP_daily_payment_DKK
    limits = {d.consumer_id: d.load_lower_kWh[19] for d in com.members}
    exposure["DP_lower_bound_active"] = exposure.DP_load_kWh.sub(exposure.consumer_id.map(limits)).abs().le(1e-5)
    close(source.groupby("consumer_id").DP_payment_DKK.sum().reindex(members.index),
          members.payment_DKK, "All member payments including hour 20")
    exposure.to_csv(folder / "q2_ir_hour20_exposure.csv", index=False)
    make_figure(data, folder)
    print("Validated the four saved schedules at fixed BB prices and all gain components.")


if __name__ == "__main__":
    run()
