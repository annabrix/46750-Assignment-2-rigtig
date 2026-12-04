# Question 2.4 · Why members gain or lose

All cost changes here compare the saved base-day settlements with the no-contract reference (R). In the tables, a positive cost change is a loss. The figure reverses this sign to show gains relative to R. The reference bill applies the full individual import tariff and subtracts export revenue net of the export tariff. The price effect reprices the reference net schedule at the posted prices, the dispatch effect changes that schedule while holding the posted prices fixed, and the operating-cost effect measures the change in load disutility and PV costs. Each row reconciles to the saved cost change within (10^{-5}) DKK.

## Who loses under DP+BB?

The four asset-free members pay **11.21–23.13 DKK/day more** for electricity. C4's schedule and operating costs match its reference case and its **23.13 DKK/day** loss is entirely a price effect. For C3_B and C4_B, the daily payment increases by **4.69** and **8.69 DKK**, respectively. C2_B actually pays **3.52 DKK/day less** for electricity, but incurs **5.21 DKK/day** more operating cost, resulting in a **1.69 DKK/day** loss. C1_B saves a similar **3.59 DKK/day** on electricity and incurs only **2.56 DKK/day** more in operating cost. Its net saving is **1.04 DKK/day**. The C1_B–C2_B comparison isolates the full-day accounting difference more directly than the hour-20 battery operation, which is the same for both.

| Member | Assets | Slope (DKK/kWh) | Price | Dispatch | Operating | Net change |
|---|---|---:|---:|---:|---:|---:|
| C1 | None | 0.25 | 20.96 | −9.70 | 2.28 | 13.54 |
| C2 | None | 0.50 | 23.18 | −11.97 | 4.94 | 16.15 |
| C3 | None | 1.00 | 23.13 | −6.00 | 4.00 | 21.13 |
| C4 | None | 2.00 | 23.13 | 0.00 | 0.00 | 23.13 |
| C2_B | Battery | 0.50 | 13.10 | −16.62 | 5.21 | 1.69 |
| C3_B | Battery | 1.00 | 13.32 | −8.63 | 2.00 | 6.69 |
| C4_B | Battery | 2.00 | 13.10 | −4.41 | 0.00 | 8.69 |
| C1_B | Battery | 0.25 | 10.97 | −14.57 | 2.56 | −1.04 |
| C1_PV | PV | 0.25 | −4.77 | −9.62 | 2.17 | −12.22 |
| C1_PVB | PV and battery | 0.25 | −13.13 | −16.22 | 2.42 | −26.93 |

Effects are in DKK/day and totals use unrounded values. [Full cap-only table](q2_cost_decomposition_cap.csv) · [Full BB table](q2_cost_decomposition_bb.csv) · [Compact CSV](q2_member_cost_comparison.csv)

## Hourly exposure and KKT evidence

At **hour 20**, nobody imports. All 16 members are at their zero load floor. The four asset-free members also have zero net exchange under R and make no payment under either settlement in this hour. Every PV-only and battery-only member exports 0.75 kWh and earns **11.94 DKK**, compared with **1.58 DKK** in R. Every member with both assets exports 1.50 kWh and earns **23.89 DKK**, compared with **3.15 DKK** in R. The additional credit relative to R is **10.37** or **20.74 DKK**, respectively. This hour partly offsets losses for the three disadvantaged battery owners and helps explain why all eight PV owners gain. It is the only hour with a change in member payments between the two saved DP settlements, within the numerical tolerance. At 2.116343 DKK/kWh in the cap-only run, the same exports earned much less. The saved price change reduces daily costs by **10.36 DKK** for each member with one asset and **20.71 DKK** for each member with both. Asset-free costs stay the same.

At **hour 12**, the 5.41 DKK/kWh price coincides with positive imports for the disadvantaged members. Relative to R, the hourly electricity payment rises by **2.59 DKK** for C1–C3, **8.00 DKK** for C4 and **3.94 DKK** for C4_B. It falls by **1.47 DKK** for C1_B, C2_B and C3_B. During hours 10–14, the lower load bound is active in all five hours for C1, C2 and their battery-only counterparts, in one hour for C3 and C3_B, and in none for C4 and C4_B. The high-load-disutility C4 therefore illustrates a costly response even with slack in the midday load floor.

The replayed KKT certificate satisfies the interior band (lvert x_t-omega_i
vertleq c_i^L), and the daily energy constraint is active for every member in both settlements. In the BB replay, (omega_i) is **1.66, 1.91, 2.41 and 3.41 DKK/kWh** across the four load classes. At hour 20 the explicit load floor is active but has zero multiplier in this certificate. The model also enforces a nonnegative load variable, so the two zero lower bounds permit different allocations of dual value. The battery discharge upper bound is active at **0.75 kWh** and has a positive multiplier of **13.81 DKK/kWh** for all battery owners in this replay. This multiplier describes local marginal value and is the same for C1_B and the three losing battery-only members.

## What is verified and what depends on the solution?

- Saved hourly load and net exchange match across cap-only and BB within tolerance. The verified settlement-price effect reproduces every daily cost change between those models. The common full schedule uses the saved centralized dispatch as a feasible witness at both price vectors.
- The original DP exports omit hourly PV, charging, discharging and SoC. Conditional LP ranges show those variables are determined by the saved hourly load, net exchange and daily operating cost except for C1_PVB and C4_PVB. For each of those two members, compatible schedules can differ by up to 0.57 kWh in hourly PV and charging, and 0.5415 kWh in SoC. Hourly discharge is determined. The reported hourly PV, charging and SoC for these two members identify the common witness. The daily settlement decomposition holds across the compatible schedules.
- KKT columns report one independent member-LP dual certificate. Alternative supporting prices, optimal schedules or dual allocations can change some hourly diagnostics and settlements. An active constraint alone does not establish a financial loss, and the saved outcomes do not establish the losses under every possible budget-balanced price vector.
- Run `python q2_member_costs.py` to reproduce the analysis. It replays the reference and supporting member LPs and checks cost reconstruction, IR counts and losses, aggregate gains, budget balance, stationarity, primal feasibility and complementary slackness. Maximum absolute primal, complementarity and stationarity residuals were (3.6\times10^{-15}), (8.6\times10^{-15}) and (8.9\times10^{-16}), respectively. The saved Q2 MILP results are used directly.

In the hourly exports, hours are numbered 1–24. The bracketed time index in KKT constraint names is zero-based. The KKT export gives bounds or row right-hand sides, slack, multipliers and separate flags for activity and positive multipliers. Equality multipliers use the signed LP convention. [Hourly payments](q2_hourly_member_payments.csv) · [High-price hours](q2_high_price_exposure.csv) · [KKT diagnostics](q2_member_kkt.csv) · [Dispatch comparison](q2_member_dispatch_comparison.csv)

The [cost-decomposition figure](figures/fig_q2_member_cost_decomposition.pdf) stacks gains and losses separately. The diamond marks net gain, with losses to the left of zero.

## Overleaf paragraph

```latex
Figure~
ef{fig:q2-member-cost-decomposition} decomposes each member's cost change relative to $mathcal{R}$ into the effect of repricing the reference schedule, the effect of changing dispatch at the posted prices, and the change in operating costs. Negative values in the figure indicate losses. Under DP+BB, the four members without PV or storage pay 11.21--23.13 DKK/day more for electricity. C4 retains its reference load schedule, so its 23.13 DKK/day loss is entirely a price effect. C1_B saves 3.59 DKK/day on electricity and incurs 2.56 DKK/day more in operating costs, yielding a net saving of 1.04 DKK/day. C2_B obtains a similar electricity saving of 3.52 DKK/day, but its operating cost rises by 5.21 DKK/day. At hour 20, all battery-only members export 0.75 kWh at their discharge limit and receive the same 11.94 DKK credit, compared with 1.58 DKK under $mathcal{R}$. Members with both PV and storage receive 23.89 DKK. In the replayed KKT solution, the zero load floor at hour 20 is active but its explicit multiplier is zero, while the discharge limit has a positive multiplier. Across cap-only DP and DP+BB, the saved loads and net exchanges coincide, and the price change accounts for all differences in daily member costs. These outcomes depend on the saved supporting prices.
```
