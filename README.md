# 46750 - Assignment 2: An Energy Community as a Flexibility Provider

Starter package for **Group Assignment 2** of *46750 - Optimization in Modern Power Systems* (DTU).
It contains the input data of every question (in `data/`), the Assignment 1 data loader extended to a
community and the scenario-generation module of Question 3 (in `src/`), and the instructions below.
The assignment text (*Assignment 2 - Instructions* in DTU Learn) is the reference for the questions; this
README documents the data and the code conventions.

**Getting your own copy.** Download the package from DTU Learn (or use the template repository, if one is
announced, with **Use this template -> Create a new repository**). Using the Python code is recommended but
not required; the input data in `data/` must be used as provided, and the scenarios of Question 3
must be drawn with the rules of the uncertainty file (the module in `src/` implements them exactly).

**Submitting your code.** As in Assignment 1: attach your complete project code as a single `.zip` to your
submission in DTU Learn, or give the link to your group's repository on the front page of your report
(accessible to the graders, not modified after the deadline). The README must let the graders reproduce
every number and figure of the report with one command per experiment; the scenarios you generate and any
data you add are part of the code deliverable and must be documented here.

## 0. Reproducing our report (group submission)

This section lists **one command per experiment** of the report. Everything below it (Sections 1-5) is the
documentation of the starter package. Run every command from the repository root, after the setup of
Section 1 (Python environment and a **full** Gurobi licence; the restricted licence is too small for Questions 2-3).
The Question 3 models were solved with **gurobipy 13.0.3**; with 14.0.0rc1 the stochastic models found no feasible
solution within the time limits.

All results are written under `results/<community>/<day>/` (default `results/base/d1/`). Unless stated otherwise,
every command uses the base community and day `d1`.

Run the main experiments for all three questions together with:

```bash
python main.py --all
```

This runs the Q1 models, settlement and sensitivity sweep, the Q2 best-response check and DP variants,
and the Q3 in-sample and out-of-sample comparison. Add flags from the tables below to include report
figures, scenario exports, or additional studies. Individual experiment flags can also be combined, for
example `python main.py --central --q2-best-response --q3-scenarios`.

### 0.1 Our code

| File | Content |
|---|---|
| `src/model.py` | `FlexibleConsumerModel`: one member's LP (Assignment 1 model), used as the reference R and as the lower level |
| `src/community_model.py` | `CommunityModel`: the community models R, I and C as one parametrized class (contract switches) |
| `q2_main.py`, `src/q2_report_pricing.py` | Question 2 report experiments and their pricing model |
| `src/dynamic_pricing.py` | `build_dp` / `solve_dp`: the bilevel pricing model DP as a MILP (members' KKT conditions with SOS1, strong-duality payments); variants `cap`, `bb`, `bb_ir`, `bb_ir_relax` |
| `src/stochastic_pricing.py` | `draw_scenarios`, `evaluate_prices` (fixed prices on any scenario set, optimistic tie-breaking) and `StochasticDP`: the stochastic models SDP^b, SDP^CVaR and SDP^CC as one parametrized class (`objective`, `budget`, `ir`, `budget_tol` for the elastic budget balance) |
| `main.py` | one command-line flag per experiment (below), the summaries, tables and figures |

### 0.2 Question 1

| Report section | Command | Output in `results/base/d1/` |
|---|---|---|
| Reference model R | `python main.py --reference` | `R_members.csv`, `R_hourly.csv` |
| Individual contracts I | `python main.py --individual` | `I_members.csv`, `I_hourly.csv` |
| Community contract C | `python main.py --central` | `C_members.csv`, `C_hourly.csv`, `C_net_consumption.csv` |
| Sensitivity (discount, cap) | `python main.py --sensitivity` | `sweep_discount.csv`, `sweep_cap.csv` |
| Settlement (budget balance, IR) | `python main.py --settlement` | `settlement_members.csv` |

From the repository root, run `python main.py --q1-figures` to reproduce all four Question 1 figures. The script writes `fig_q1_RIC_comparison.png`, `fig_q1_RIC_gap.png`, `fig_q1_hourly_import.png`, and `fig_q1_member_gains.png` under `results/`. If the base-case settlement CSV is missing, the script generates it before plotting member gains.

### 0.3 Question 2

The Question 2 experiments write to `results/base/d1/Q2/` by default.

| Experiment | Command |
|---|---|
| C's dispatch is each member's best response | `python main.py --q2-best-response` |
| DP with the cap only | `python main.py --q2 cap` |
| DP with budget balance | `python main.py --q2 bb` |
| DP with budget balance and IR | `python main.py --q2 bb_ir` |
| DP with budget balance and relaxed IR | `python main.py --q2 bb_ir_relax` |
| DP over seven tariff discounts | `python main.py --q2-sensitivity` |
| DP over five cap factors | `python main.py --q2-cap-sensitivity` |
| Redraw the price and member-gains figures from the saved overview | `python main.py --q2-figures` |
| Generate tables from saved base-day results | `python main.py --q2-report tables` |

Additional Q2 report diagnostics are listed under `--q2-report` in `python main.py --help`.

The IR relaxation can stop at its time limit, so its value is an upper bound and can differ between machines.
Use `--q2-time-limit` to set the limit in seconds. The deterministic DP implementation used by Question 3
is separately available through `--q2-dp` and `--q2-dp-sensitivity`, with output under `Q2_dp/`.

### 0.4 Question 3

**Scenario data.** From the repository root, run the following command to regenerate all seven scenario CSVs used in Question 3. It uses the same scenario generator as the experiments and does not run the optimization models.

```bash
python main.py --q3-scenarios
```

| Experiment | Uniform range for theta | Training scenarios (seed 1) | Test scenarios (seed 100) | Output folder |
|---|---|---|---|---|
| Base case and sample-size study | [0.8, 1.2] | 2, 3, 5 and 10 | 100 | `results/base/d1/Q3/` |
| Wider uncertainty | [0.6, 1.4] | 5 | 100 | `results/base/d1/Q3_theta0.6-1.4/` |

The base range comes from `data/preference_uncertainty_params.json`. The wider experiment overrides the bounds. Each file is named `q3_scenarios_seed<seed>_N<count>_theta.csv`. For example, the wider experiment's test draws are in `results/base/d1/Q3_theta0.6-1.4/q3_scenarios_seed100_N100_theta.csv`.

Each row is one joint scenario. The first column identifies the scenario, and the remaining 16 columns contain the dimensionless profile exponent drawn independently for each member. A member uses the same exponent in every hour of that scenario, giving the hourly profile factor `rho_t^theta`. The base training sets are nested: the first five rows of the 10-scenario file reproduce the five-scenario file. Within each uncertainty range, every model is evaluated on the same 100 test scenarios.

**Saved solutions.** Every solved stochastic model is saved as `<tag>_prices.csv` (the 24 prices) and
`<tag>_solve.csv` (status, solve time, MIP gap, model size), for example `SDP_b_N5_seed1`,
`SDP_CVaR_a0.2_b0.5_N5_seed1`, `SDP_CC_eps0_tol1_btol0.5_N5_seed1`, `SDP_b_btol0.5_N10_seed1`. A later command loads
the saved prices instead of solving again (add `--q3-resolve` to solve again), so the evaluation and the figures can
be reproduced in minutes from the saved files in `results/base/d1/Q3/`. Solving from scratch takes the times given
in the last column.

| Report section | Command | Output in `results/base/d1/Q3/` | Time from scratch |
|---|---|---|---|
| 3.1 DP prices on 100 test scenarios | `python main.py --q3-baseline` | `q3_baseline_scenario.csv`, `q3_baseline_member.csv`, `q3_scenarios_seed100_theta.csv` | ~10 min |
| 3.2-3.3 Validation of the variations (limit cases beta_r = 0 and eps = 1 reproduce SDP^b, predicted ordering of the in-sample costs, on 2 scenarios) | `python main.py --q3-validate` | printed; saved run in `q3_validate.log` | ~10 min |
| 3.4 SDP^b, SDP^CVaR (alpha = 0.2, beta_r = 0.5), SDP^CC (eps = 0.2) vs DP, in- and out-of-sample | `python main.py --q3-sdp --q3-models b,cvar,cc --q3-time-limit 300` | `q3_prices.csv/.png`, `q3_sdp_summary.csv`, `q3_sdp_scenarios.csv`, `q3_sdp_members.csv`, `q3_oos_distribution.png/.pdf` | ~1 h |
| 3.4 SDP^CC with eps = 0 (elastic budget band 0.5 DKK, deficit tolerance 1 DKK) | `python main.py --q3-sdp --q3-models b,cvar,cc --q3-eps 0 --q3-deficit-tol 1 --q3-cc-budget-tol 0.5 --q3-time-limit 1800` | `SDP_CC_eps0_tol1_btol0.5_N5_seed1_*`, `q3_sdp_summary_N5_seed1_eps0_tol1_a0.2_b0.5_btol0.5.csv` | ~30 min |
| 3.4 SDP^CC with eps = 0, wider budget band 1.5 DKK (second run) | `python main.py --q3-sdp --q3-models b,cvar,cc --q3-eps 0 --q3-deficit-tol 1 --q3-cc-budget-tol 1.5 --q3-time-limit 1800` | `SDP_CC_eps0_tol1_btol1.5_N5_seed1_*`, `q3_sdp_summary_N5_seed1_eps0_tol1_a0.2_b0.5_btol1.5.csv` | ~30 min |
| 3.5 Number of in-sample scenarios N = 2, 3, 5, 10 (elastic budget band 0.5 DKK, day-by-day warm start) | `python main.py --q3-nstudy --q3-ns 2,3,5,10 --q3-time-limit 1800` | `q3_nstudy_summary.csv`, `q3_nstudy_scenarios.csv`, `q3_nstudy.png/.pdf` | ~2 h |
| 3.6 Sensitivity: beta_r = 0, 0.25, 0.5, 0.75, 1 of SDP^CVaR and eps = 0 of SDP^CC | `python main.py --q3-risk --q3-epss 0 --q3-deficit-tol 1 --q3-cc-budget-tol 0.5 --q3-time-limit 900` | `q3_risk_summary.csv`, `q3_risk.png/.pdf` | ~1 h |
| 3.6 More uncertain members: theta in [0.6, 1.4] | `python main.py --q3-risk --q3-theta-range 0.6,1.4 --q3-elastic --q3-epss "," --q3-betas 0,0.5,1 --q3-time-limit 900` | `results/base/d1/Q3_theta0.6-1.4/` | ~1.5 h |

Notes:

- Runs of `--q3-sdp` with non-default settings (such as the eps = 0 runs of 3.4) write their own files, named
  `q3_sdp_summary_<settings>.csv` etc., and no figure, so they never overwrite the table and figure of the report.
- The first eps = 0 attempts of 3.4, without the elastic band (drop `--q3-cc-budget-tol`, with `--q3-deficit-tol 1`
  or `1.5` and a time limit of 300 s or 1200 s), find no feasible prices, so they save no solution.
- The elastic budget balance (`--q3-budget-tol`, default 0.5 DKK/day; `--q3-cc-budget-tol` for SDP^CC) lets the
  expected budget miss zero by up to the band for free and penalizes the rest with 100 DKK per DKK, so that any
  warm-start prices are feasible. The `budget_slack_DKK` column of the summaries shows that the penalized part
  ends at zero.
- `--q3-epss ","` is an empty list in PowerShell (an empty string `""` is dropped by PowerShell).
- `--q3-plot` redraws the 3.4 figures from the saved CSV files without solving; `--q3-verbose` prints the Gurobi log.

## 1. Setup

### 1.1 Python environment

Use one of the two options (both install the same packages).

**Option A - pip and venv**
```bash
python -m venv venv
source venv/bin/activate            # macOS / Linux
# venv\Scripts\activate.bat         # Windows cmd
# venv\Scripts\Activate.ps1         # Windows PowerShell
pip install -r requirements.txt
```

**Option B - conda**
```bash
conda env create -f environment.yaml
conda activate 46750-a2
```

### 1.2 Gurobi licence

The code uses [Gurobi](https://www.gurobi.com) through the `gurobipy` package. **The restricted licence
shipped with the package (2000 variables/constraints) is not large enough for Questions 2 and 3** - sixteen
members' KKT systems with binaries, replicated per scenario. Request the
free [academic licence](https://www.gurobi.com/academia/academic-program-and-licenses/) with your DTU
e-mail and activate it with `grbgetkey <your-key>` (on the DTU network or VPN) before you start. Every member's
problem is a linear program, so the single-level reformulations of Questions 2-3 are mixed-integer linear programs (KKT
conditions, big-M or SOS1 complementarity, strong-duality linearization of the payments); use a time limit and a MIP gap.

### 1.3 Check that everything works
```bash
python main.py                  # loads the base case (16 members, day d1) and prints a summary
python main.py --members        # ... plus the Assignment 1 summary of every member
python main.py --demo           # ... plus the scenario-generation demonstration (Question 3)
```

## 2. Repository structure

```
main.py                        Entry point: load a community -> summarize (extend with one function per experiment)
src/
  data_loader.py               load_community("base", day="d1") -> CommunityData:
                                 .members     one Assignment 1 InputData per member (same attribute names as in Assignment 1)
                                 .contract    ContractData: cap, penalty, discount, individual caps and shares of model I
  scenario_generation.py       Question 3: independent preference scenarios per member, merged into joint scenarios (numpy only)
data/
  appliance_params.json        SHARED catalogue (Assignment 1 format): the loads FL_L1-FL_L4 (linear disutility 0.25-2.0 DKK/kWh), PV_01_S, BAT_01_S
  bus_params.json              SHARED connection point: day-1 prices and the grid tariffs (unchanged from Assignment 1)
  weekly_profiles.json         Seven days d1-d7 of prices, PV availability ratios and reference load factors
  params_community_base.json   The base-case community (16 members: 4 slopes x 4 asset classes) - the Assignment 1 case-file format (the only community shipped)
  dso_contract_params.json     The capacity limitation contract and the individual contracts of the benchmark model I
  preference_uncertainty_params.json   Question 3: uncertainty about the members' preference parameters
  community_base_case.png/.svg, setup_R.png/.svg, setup_I.png/.svg   Figures 1-3 of the assignment (reference, individual contracts, community contract; schematic)
  fig_q3_scenarios.png/.svg    Figure 4 of the assignment (how the scenarios of Question 3 are generated)
results/                       Written by your code (git-ignored)
requirements.txt, environment.yaml, .gitignore
```

No model code is shipped. Your Assignment 1 code base - the `FlexibleConsumerModel` built on `InputData`,
your scenario helpers and your plotting - is the natural starting point: every member of the community
*is* an Assignment 1 consumer, loaded into the same `InputData` class (Section 4). Build the community
models of the assignment (R, I, C, DP, ...) as one parametrized class with switches rather than as copies,
and the variations of the base case (Section 4.3) as named configurations.

## 3. How to use the code

**From a notebook or your own script** (run from the repository root):
```python
from src.data_loader import load_community
from src import scenario_generation as sg

com = load_community("base")                       # day d1
print(com.summary())
for m in com.members:                              # Assignment 1 InputData objects
    print(m.consumer_id, m.archetype, m.linear_disutility, m.min_daily_energy_kWh, m.pv_max_kW, m.battery_capacity_kWh)

cap   = com.contract.capacity_limit_kW             # 24 values, kW, at the connection point
beta  = com.contract.tariff_discount_ratio         # 0.75 in the base case
alpha = com.contract.penalty_DKK_per_kWh           # 10 in the base case
cap_i = com.contract.individual_capacity_limit_kW  # {consumer_id: 24 values}  (benchmark model I)

com_d4 = load_community("base", day="d4")          # another day of the week (prices, PV, reference profiles and cap)
com_nb = load_community("base")                    # a member-mix variation, built in code (Section 4.3): no batteries
for m in com_nb.members:
    for k in [k for k in vars(m) if k.startswith("battery_")]:
        setattr(m, k, None)

# Question 3: five joint scenarios with the members' reference profiles uncertain (the daily minimum follows); cL at its base value
app, par = com.raw["appliance_params"], com.raw["params"]
rules3 = sg.load_json("preference_uncertainty_params.json")
scenarios = sg.draw_preference_scenarios(app, par, rules3, n=5, seed=1)                  # quantities=("profile",) by default
# ... or tune the hyper-parameters per quantity and per member, draw, and merge yourself:
spec = sg.rules_to_spec(rules3, [c["consumer_id"] for c in par["consumers"]])
sg.set_rule(spec, "profile", None, n_scenarios=10, lo=0.9, hi=1.1, mean=1.0, kappa=4.0)  # all members
sg.set_rule(spec, "cL", "C4", n_scenarios=10, lo=0.6, hi=1.4, mean=1.0, kappa=2.0)       # one member; cL uncertain as a variation
scaling = sg.draw_scaling_scenarios(spec, seed=1)                 # {quantity: {consumer_id: array of theta}}
joint = sg.merge_scenarios(app, par, scaling, mode="aligned")     # joint scenarios with .index, .theta, .members

```

**Conventions.** The hourly resolution makes kW and kWh/h numerically interchangeable, as in Assignment 1.
`InputData` carries the *full* tariffs of `bus_params.json`; the discount of the contract is in
`ContractData.tariff_discount_ratio` and applies to the metered flows of the community (model C) or of the
member (model I) as the assignment defines them. The notation of the assignment follows Assignment 1
(price p_t, tariffs tau_imp / tau_exp, member variables q_imp, q_exp, l, g, battery p_ch, p_dis, s) with a
member index; the community's import and export at the connection point are P_imp_t and P_exp_t, the cap
is P_DSO_t (`capacity_limit_kW`).

## 4. Input data

All input data lives in `data/`, in the conventions of Assignment 1: every field name carries its unit
(`_kW`, `_kWh`, `_KWh_per_hour`, `_DKK_per_kWh`, `_DKK_per_kWh2`), ratios and capacity factors are
dimensionless fractions of the corresponding maximum, every time series is a list of 24 hourly values (hour 0
to 23), `null` means "not applicable", and a community file composes its members from the shared catalogue by
appliance ID. Section 4.1 describes how the members are built; Section 4.2 gives the structure of every file; Section 4.3 says how to build variations of the base case.

### 4.1 The members and the base case

**The members.** Every member is one Assignment 1 consumer with **one load model and an asset mix**:

* *Load* - the structure of the Assignment 1 load (Question 2), with the same parameters for every member except the slope of
  the disutility: a preferred hourly profile `reference_load[t]` = `max_load_KWh_per_hour` x `reference_load_capacity_factor[t]`
  (`max_load_KWh_per_hour` = 3 kWh/h is the connection capacity; 16.2 kWh/day on `d1`); a **maximum hourly deviation**
  `max_hourly_deviation_kWh` = 1 kWh from the reference, so that the hourly bounds are `load_lower_kWh[t]` = max(0, reference - 1)
  and `load_upper_kWh[t]` = min(3, reference + 1) (the loader computes them); a **linear** disutility c_L (DKK/kWh) on the
  absolute hourly deviation from the reference; and a minimum daily
  energy **equal to the daily reference energy**, E_min = sum_t reference_load[t] (16.2 kWh on `d1`; `min_total_energy_rule`
  in the catalogue, and the loader sets the value from the profile of the day loaded). Four slopes exist in the catalogue
  and every member has one of them:

  | Load | c_L (DKK/kWh) | Behaviour against the day's price spread (0.85-2.50 DKK/kWh) |
  |---|---|---|
  | `FL_L1` | 0.25 | shifts on the day-ahead prices alone |
  | `FL_L2` | 0.5 | shifts on the larger price differences of the day |
  | `FL_L3` | 1.0 | shifts only when the cap rent adds to the price difference |
  | `FL_L4` | 2.0 | keeps its profile and pays |

  The daily minimum fixes how much a member uses over the day; the slope fixes when; the deviation limit fixes how much can
  move in one hour, so that the stiffer classes are called only in the most congested hours. With a linear disutility a member keeps
  its reference in an hour as long as the price differs from its internal value of a kWh of daily need (the multiplier of
  the daily minimum) by less than c_L, and otherwise moves the hour's load to a bound; at a price exactly c_L away it is
  indifferent (its problem is a linear program). `InputData.slope_class` returns 1-4 (1 = most flexible).
* *Assets* - with or without a PV system (`PV_01_S`: 3 kW, the day's availability profile, marginal cost 1.41 DKK/kWh;
  `has_pv`) and with or without a battery (`BAT_01_S`: 2 kWh, 0.75 kW charge/discharge, efficiencies 0.95, initial state of
  charge 50 %, end-of-day treatment your choice; `has_battery`). `InputData.archetype` combines slope class and assets:
  `"L1+PV+BAT"`, `"L3+PV"`, `"L4"` (no assets), ...

**Base case** (`params_community_base.json`, day `d1`): 16 small members, one per combination of a slope and an asset class;
the ID carries the slope index and the assets (`C3_PV` = `FL_L3` with a PV system and no battery):

| Load (slope) | no asset | PV | battery | PV and battery |
|---|---|---|---|---|
| `FL_L1` (0.25) | `C1` | `C1_PV` | `C1_B` | `C1_PVB` |
| `FL_L2` (0.5) | `C2` | `C2_PV` | `C2_B` | `C2_PVB` |
| `FL_L3` (1.0) | `C3` | `C3_PV` | `C3_B` | `C3_PVB` |
| `FL_L4` (2.0) | `C4` | `C4_PV` | `C4_B` | `C4_PVB` |

48 kW of connected load, 24 kW of PV (8 systems), 8 batteries. The eight members without PV import their whole daily energy
(16.2 kWh on `d1`) and are what makes the exchange inside the community non-trivial; the low-slope members and the batteries
are where the community's flexibility comes from. `load_community("base")` returns the members in the order of the table, row by row.

Only this community is shipped. Variations of the member mix are built in code, or as your own community file (Section 4.3).

### 4.2 File structures

#### `appliance_params.json` - the shared catalogue (Assignment 1 format)

| Key | Type | Content |
|---|---|---|
| `description` | str | what the catalogue holds |
| `DERs[]` | list | `DER_id` (`PV_01_S`), `DER_type` (`"PV"`), `max_power_kW` (3.0), `marginal_cost_DKK_per_kWh` (1.41), `hourly_profile_ratio[24]` (day `d1`), `hourly_profile_ratio_next_day[24]` (day `d2`) |
| `loads[]` | list | `load_id` (`FL_L1`-`FL_L4`), `load_type`, `consumption_utility_DKK_per_kWh` (`null`), `linear_disutility_DKK_per_kWh` (0.25 / 0.5 / 1.0 / 2.0), `quadratic_disutility_DKK_per_kWh2` (`null`), `min_total_energy_per_day_kWh` (16.17 = the daily reference energy of `d1`), `min_total_energy_rule` (the daily minimum equals the daily reference energy; the loader sets it per day), `max_load_KWh_per_hour` (3.0), `min_load_KWh_per_hour` (0.0), `max_hourly_deviation_kWh` (1.0), `hourly_bounds_rule` (text), `reference_load_capacity_factor[24]` (day `d1`), `reference_hourly_profile_ratio_next_day[24]` (day `d2`) |
| `storages[]` | list | `storage_id` (`BAT_01_S`), `storage_type`, `storage_capacity_kWh` (2.0), `max_charging_power_kW` / `max_discharging_power_kW` (0.75), `charging_efficiency` / `discharging_efficiency` (0.95), `initial_state_of_charge_ratio` (0.5) |

The profiles in the catalogue are those of day `d1`; the loader replaces them by the profiles of the day you ask for.

#### `bus_params.json` - the connection point (unchanged from Assignment 1)

A list with one bus: `bus_id` (`"Bus1"`), `import_tariff_DKK_per_kWh` (0.5), `export_tariff_DKK_per_kWh` (0.4),
`max_import_kW` / `max_export_kW` (`null`: the cap of the contract, not a physical limit, bounds the import),
`energy_price_DKK_per_kWh[24]` (day `d1`), `energy_price_next_day_DKK_per_kWh[24]` (day `d2`).

#### `weekly_profiles.json` - one week of daily profiles

| Key | Type | Content |
|---|---|---|
| `description`, `base_day` | str | `base_day` is `"d1"` |
| `days.<d>` for `d1` ... `d7` | dict | `name` (the day's story), `energy_price_DKK_per_kWh[24]`, `pv_hourly_profile_ratio[24]` (common to every PV system), `reference_load_capacity_factor[24]` (common to the four loads; the reference load is this factor x `max_load_KWh_per_hour`) |

`d1` and `d2` are the two days of Assignment 1; `d3`-`d7` are constructed from them. `load_community(..., day="d3")`
writes a day's profiles into the Assignment 1 fields; `scenario_generation.day_data` does the same on the raw
dictionaries, for your own loader. The "next day" of `d7` is `d1`.

#### `params_community_<name>.json` - a community (Assignment 1 case-file format)

| Key | Type | Content |
|---|---|---|
| `community_id`, `description` | str | |
| `consumers[]` | list of 16 | `consumer_id` (`C<k>`, `C<k>_PV`, `C<k>_B`, `C<k>_PVB`, k = 1..4), `connection_bus` (`"Bus1"` for every member: they share the meter), `list_appliances` (IDs from the catalogue: optionally `PV_01_S`, exactly one load `FL_L<k>`, optionally `BAT_01_S`) |
| `hyperparameters` | `null` | |

One file is shipped (`base`, Section 4.1). You may add your own `params_community_<name>.json` in the same format and load it with `load_community("<name>")`.

#### `dso_contract_params.json` - the capacity limitation contract

| Key | Type | Content |
|---|---|---|
| `contract_id`, `description`, `connection_point_bus` | str | |
| `tariff_discount_ratio` | float | beta = 0.75: the contract holder pays (1 - beta) x the tariffs of `bus_params.json` on its metered import and export |
| `penalty_DKK_per_kWh` | float | alpha = 10: per kWh imported above the cap in an hour |
| `capacity_limit_kW[24]` | list | the base cap: day `d1`, constant over the hours (9.4 kW) |
| `capacity_limit_rule` | str | cap = f x E / 24 in every hour (a feeder capacity), E = daily import of the reference model R on the day, f the energy factor; scale the constant to vary the tightness |
| `capacity_limit_daily_energy_factor` | float | f = 1.3 |
| `capacity_limit_daily_energy_kWh` | float | f x E on `d1` |
| `export_capacity_limit_kW` | `null` | no export cap |
| `capacity_limits_by_day_kW.<d>` | list | the cap of every day `d1`-`d7` (24 equal values) |
| `reference_model_R_by_day.<d>` | dict | `daily_import_kWh`, `peak_import_kW`, `cost_DKK`, `exceedance_kWh` of the reference model R (members alone, no contract) - to check your model R |
| `individual_contracts.rule` | str | model I: cap_{i,t} = share_i x cap_t, share_i proportional to the member's net import in R on the day |
| `individual_contracts.net_import_in_R_kWh_d1` | dict | consumer_id -> kWh |
| `individual_contracts.share`, `.share_by_day.<d>` | dict | consumer_id -> share (day `d1`; every day) |
| `individual_contracts.individual_capacity_limit_kW_d1` | dict | consumer_id -> 24 values |
| `individual_contracts.alternative_split_rules` | dict | `capacity` (rule text, `max_import_capacity_kW` and `share` per member), `peak`, `energy_gross`, `hourly` (rule texts) |

The shares of the file are those of the base community; for a member-mix variant R changes, so the loader falls back on
the capacity rule (`ContractData.share_rule == "capacity"`) - recompute the net-import shares with your own model R if
you keep the base rule.

#### `preference_uncertainty_params.json` - Question 3

The reference profile of every load is uncertain (the base study), and its disutility slope can be made uncertain as a variation. Each
uncertain quantity is driven by **one scaling parameter theta** per member, drawn from a scaled Beta distribution:

    theta ~ lo + (hi - lo) x Beta(a, b),    a = kappa (mean - lo) / (hi - lo),    b = kappa - a

- `lo`, `hi`: hard bounds, never violated (no clipping);
- `mean`: where the scenarios are centred (1 = the base case; another value shifts them);
- `kappa`: concentration, i.e. how uncertain: Var theta = (hi - lo)^2 mu (1 - mu) / (kappa + 1) with mu = (mean - lo)/(hi - lo);
  kappa -> infinity is deterministic, kappa = 2 with the mean at the midpoint is Uniform(lo, hi), kappa < 2 is U-shaped.
  The code computes a and b (`BetaRule.ab`); check them when you tune - a or b below 1 piles density at a bound;
- `n_scenarios`: 1 means the quantity is not uncertain in the experiment (its single scenario is the base value, theta = 1).

| Key | Quantity | Rule | Defaults (base = Uniform) |
|---|---|---|---|
| `quantities.profile` | `reference_load_capacity_factor` rho_t | rho_t ^ theta, one theta per member for all hours (keeps 0 and 1 fixed, stays in [0, 1]); the daily minimum follows: `min_total_energy_per_day_kWh` = max_load x sum_t rho_t^theta in every scenario | 5 scenarios, [0.8, 1.2], mean 1, kappa 2 |
| `quantities.cL` | `linear_disutility_DKK_per_kWh` | value x theta (a variation: not uncertain in the base study) | 1 scenario; when uncertain [0.6, 1.4], mean 1, kappa 2 |
| `daily_minimum_rule` | the rule above, in words | | |
| `per_consumer` | overrides `{quantity: {consumer_id: {...}}}` of any hyper-parameter | | empty |
| `merging` | how independent draws become joint scenarios: joint scenario s takes scenario s of every uncertain (quantity, member) pair (`aligned`; the code also offers `random` and `product`) | | `aligned` |
| `scenarios` | in-sample sizes to study, out-of-sample size, seed policy | | 5 and 10, 100 |

Code (`src/scenario_generation.py`): `rules_to_spec(rules, consumer_ids)` -> `{quantity: {consumer_id: BetaRule}}`;
`set_rule(spec, quantity, consumer_id or None, **hyper-parameters)`; `draw_scaling_scenarios(spec, seed)` -> independent
scenarios of theta per quantity and per member (each pair has its own random stream, so changing one pair's `n_scenarios`
does not change the others' draws); `merge_scenarios(app, community, scaling, mode="aligned")` -> joint scenarios,
each with `index[(quantity, consumer_id)]` (which independent scenario it took), `theta[quantity][consumer_id]` and
`members[consumer_id] -> {appliance_id: scaled appliance dict}`; `draw_preference_scenarios(app, community, rules, n, seed,
quantities)` does the three steps in one call with the file's hyper-parameters; `expected_preference_scenario` is the
baseline (theta = 1 everywhere).

#### Figures

`community_base_case.png/.svg`, `setup_R.png/.svg`, `setup_I.png/.svg`: Figures 1-3 of the assignment (schematic); `fig_q3_scenarios` (.png/.svg): Figure 4, the scenario generation of Question 3.

### 4.3 Variations of the base case

Every sensitivity analysis is a variation of the base case, built *in code* from the loaded objects. The data files are
never edited, so that base-case results are on the data as provided and comparable across groups. Table 11 of the
assignment gives the same list with the rules that keep a variation consistent.

| Dimension | What to change | Rules |
|---|---|---|
| a) Member mix | After `load_community("base")`, edit `com.members`: drop or duplicate `InputData` objects (new `consumer_id` for a copy); change the load slope `linear_disutility` (0.25 to 2.0); remove a PV system (`pv_max_kW = 0`, `pv_available` zero) or a battery (`battery_*` = `None`), or add them with the catalogue values. Or write your own `params_community_<name>.json` (Section 4.2) and load it by name. | One connection point. Recompute the reference import `E^R`, the cap (`f x E^R`, same profile shape) and the shares `kappa_i` from your own model R for the new mix: the loader's shares for a non-base community (`share_rule = "capacity"`) are a placeholder. Name the mix and state what changed. Not required by any question. |
| b) Daily conditions | `load_community("base", day="d3")`, `d1`-`d7`: prices, PV availability, reference profiles and daily minimum, and the cap of that day, all together. | Never combine the prices of one day with the PV or the cap of another. `d1` and `d2` are the Assignment 1 days. |
| c) Contract | `com.contract.tariff_discount_ratio` (beta), `.penalty_DKK_per_kWh` (alpha), `.export_capacity_limit_kW`. Cap tightness: multiply `.capacity_limit_kW` by `f'/1.3`; a time-varying cap profile is a variation of your own. Split rule of the individual contracts: recompute `.share` from your model R with another rule of `dso_contract_params.json / individual_contracts / alternative_split_rules` (peak, gross energy, hourly, capacity) and `.individual_capacity_limit_kW = kappa_i x cap`. | Shares sum to one. Compare I and C under the same contract. Name the benchmark by its split rule. |
| d) Members' parameters | On each `InputData`: `linear_disutility` (one factor for all members keeps the ordering of the slopes); `max_hourly_deviation_kWh` (recompute `load_lower_kWh` / `load_upper_kWh`); `min_daily_energy_kWh` as a ratio of `reference_load.sum()`; `pv_max_kW` (rescale `pv_available`); `battery_capacity_kWh` (scale `battery_max_charge_kW` / `battery_max_discharge_kW` with it). | Keep `reference_load <= load_max_kWh`. A daily minimum above the reference energy forces consumption beyond the preferred profile: say so if intended. Change the same parameter for all members unless heterogeneity is the point. |
| e) Model variations | Switches of your model class (battery end-of-day; cap as hard constraint or penalty; Question 2 objective, requirements, hard or soft, price bound and regularization; Question 3 cap treatment, requirements per scenario or in expectation, risk measure). | One switch at a time, on the same data. Name the variant with a superscript. |
| f) Uncertainty, Question 3 | `sg.set_rule(spec, quantity, consumer_id, n_scenarios=..., lo=..., hi=..., mean=..., kappa=...)` for `"profile"` (the base study) or `"cL"` (the disutility slope uncertain instead, or as well); in-sample `N`, out-of-sample size, seeds. | Same out-of-sample set and common random numbers across the models compared. Seeds reported. |

Write each variation as a small function that returns a modified copy (`with_discount(com, 0.25)`, `without_batteries(com)`),
so that every variant is reproducible from a name and a value, and run your model class over the variants as named
configurations with outputs saved under `results/`. If you add appliances, communities or scenarios, follow the same
file structures and document them here (file, fields, units, seeds).

## 5. What is expected of your code

As in Assignment 1: keep data loading, model building, solving and plotting separate; document every function you add
(a short docstring with inputs, outputs and units); make each experiment of the report runnable with a single command
and save its outputs under `results/`; fix and report the seeds of every scenario set; and commit regularly with
meaningful messages - the git history is also a record of everyone's contribution. The graders should be able to open
the code, follow this README, and reproduce every number and figure of the report.
