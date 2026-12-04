"""Export report-sign KKT diagnostics for C4 and C1_B at saved DP+BB prices."""

import numpy as np
import pandas as pd

from q2_audit import close, read
from q2_member_costs import FOLDER, witness_kkt
from src.data_loader import load_community


def run(folder=FOLDER):
    com = load_community()
    dispatch = read(folder, "C_dispatch").set_index("variable").value.to_dict()
    saved = read(folder, "DP_bb_members").set_index("consumer_id")
    prices = read(folder, "DP_bb_hourly").sort_values("hour").x.to_numpy()
    hourly = read(folder, "q2_ir_focused_hourly")

    for name in ("C4", "C1_B"):
        member = next(d for d in com.members if d.consumer_id == name)
        frame = hourly.loc[hourly.consumer_id.eq(name)].sort_values("hour").copy()
        replay, rows, primal, comp, station = witness_kkt(member, prices, dispatch)
        close(replay["cost"], saved.loc[name, "cost_DKK"], f"{name}: independent optimum")
        close(frame.price_DKK_per_kWh, prices, f"{name}: price vector")
        for family, column in (("load", "DP_load_kWh"), ("q", "DP_q_kWh")):
            close(frame[column], [saved.loc[name, f"{family}_{t}"] for t in range(24)],
                  f"{name}: saved {family}")
            close(frame[column], [dispatch[v.VarName] for v in replay["block"]["v"][family].values()],
                  f"{name}: witness {family}")
        certificate = pd.DataFrame(rows).set_index(["constraint", "kind"])

        def multipliers(family, kind):
            return np.array([certificate.at[(f"{family}[{name}][{t}]", kind), "multiplier"]
                             for t in range(24)])

        # Gurobi Pi has the opposite sign to the report's equality multiplier.
        nu = -multipliers("deviation", "equality")
        omega = certificate.at[(f"daily_min[{name}]", "lower"), "multiplier"]
        implicit_floor = multipliers("load", "lower")
        lower = multipliers("load_lower", "lower")
        upper = multipliers("load_upper", "upper")
        mp_up = multipliers("dev_up", "lower")
        mp_down = multipliers("dev_down", "lower")
        load_station = prices + nu - omega - lower - implicit_floor + upper
        close(load_station, 0, f"{name}: load stationarity")
        close(member.linear_disutility - nu - mp_up, 0, f"{name}: upward deviation stationarity")
        close(member.linear_disutility + nu - mp_down, 0, f"{name}: downward deviation stationarity")
        interior = ~(frame.load_lower_active | frame.load_upper_active)
        close((np.abs(prices[interior] - omega) - member.linear_disutility).clip(min=0), 0,
              f"{name}: interior load band")
        frame = frame.drop(columns=["soc_balance_multiplier", "soc_balance_active",
                                    "soc_balance_positive_multiplier"])
        frame["nu_DKK_per_kWh"] = nu
        frame["omega_DKK_per_kWh"] = omega
        frame["load_lower_multiplier"] = lower
        frame["load_upper_multiplier"] = upper
        frame["implicit_load_floor_multiplier"] = implicit_floor
        frame["deviation_up_lower_multiplier"] = mp_up
        frame["deviation_down_lower_multiplier"] = mp_down
        frame["price_minus_omega_DKK_per_kWh"] = prices - omega
        frame["load_stationarity_residual"] = load_station
        frame["max_primal_residual"] = primal
        frame["max_complementarity_residual"] = comp
        frame["max_stationarity_residual"] = station

        if member.has_battery:
            for family in ("charge", "discharge", "soc"):
                close(frame[f"DP_{family}_kWh"],
                      [dispatch[v.VarName] for v in replay["block"]["v"][family].values()],
                      f"{name}: witness {family}")
            psi = -multipliers("soc_balance", "equality")
            eta_c = member.battery_charging_efficiency
            eta_d = member.battery_discharging_efficiency
            close(frame.DP_q_kWh, frame.DP_load_kWh + frame.DP_charge_kWh
                  - frame.DP_discharge_kWh, "C1_B hourly energy balance")
            close(frame.reference_net_kWh, frame.reference_load_kWh + frame.reference_charge_kWh
                  - frame.reference_discharge_kWh, "C1_B reference energy balance")
            for family, threshold, equation in (
                ("charge", eta_c * psi, prices - eta_c * psi),
                ("discharge", psi / eta_d, -prices + psi / eta_d),
            ):
                lo, hi = multipliers(family, "lower"), multipliers(family, "upper")
                residual = equation - lo + hi
                close(residual, 0, f"{name}: {family} stationarity")
                frame[f"{family}_threshold_DKK_per_kWh"] = threshold
                frame[f"{family}_stationarity_residual"] = residual
            soc = frame.DP_soc_kWh.to_numpy()
            previous = np.r_[member.battery_initial_soc_kWh, soc[:-1]]
            soc_residual = soc - previous - eta_c * frame.DP_charge_kWh + frame.DP_discharge_kWh / eta_d
            close(soc_residual, 0, "C1_B SoC recursion")
            terminal = certificate.at[(f"soc_end[{name}]", "lower"), "multiplier"]
            soc_station = (psi - np.r_[psi[1:], terminal]
                           - multipliers("soc", "lower") + multipliers("soc", "upper"))
            close(soc_station, 0, "C1_B SoC stationarity including terminal floor")
            frame["psi_DKK_per_kWh"] = psi
            frame["soc_balance_residual_kWh"] = soc_residual
            frame["soc_stationarity_residual"] = soc_station
        else:
            # At the two edges of the interior band, a shift can tie the saved schedule.
            load = frame.DP_load_kWh.to_numpy().copy()
            load[[0, 11]] += [1, -1]
            close(load.sum(), frame.DP_load_kWh.sum(), "C4 alternative daily energy")
            if not ((load >= member.load_lower_kWh - 1e-5)
                    & (load <= member.load_upper_kWh + 1e-5)).all():
                raise ValueError("C4 alternative violates load bounds")
            cost = prices @ load + member.linear_disutility * abs(load-member.reference_load).sum()
            close(cost, saved.loc[name, "cost_DKK"], "C4 alternative ties the saved response")
            frame["example_alternative_optimal_load_kWh"] = load
            frame = frame.drop(columns=[c for c in frame if any(
                word in c for word in ("charge", "soc"))])
        frame.to_csv(folder / f"q2_kkt_{name}.csv", index=False)
    print("Both 24-hour KKT tables verified, including C4's cost-neutral alternative.")


if __name__ == "__main__":
    run()
