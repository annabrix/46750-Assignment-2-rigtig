# Question 2.4 · Why individually optimal schedules can leave members worse off

The analysis uses the saved base-day DP+BB settlement and the no-contract reference R. It prices the saved net exchanges at the saved hourly prices and verifies that the saved schedules attain the independently optimized member LP costs. The gain decomposition uses the sign convention that positive values are savings.

| Member | Disutility slope (DKK/kWh) | Total absolute deviation R → BB (kWh) | BB hours at lower / upper load bound | Price gain | Dispatch gain | Operating gain | Net gain |
|---|---:|---:|---:|---:|---:|---:|---:|
| C4 | 2.00 | 0.00 → 0.00 | 10 / 0 | −23.13 | 0.00 | 0.00 | **−23.13** |
| C1_B | 0.25 | 3.90 → 14.12 | 12 / 7 | −10.97 | +14.57 | −2.56 | **+1.04** |
| C1 | 0.25 | 4.60 → 13.74 | 11 / 6 | −20.96 | +9.70 | −2.28 | **−13.54** |
| C4_B | 2.00 | 0.00 → 0.00 | 10 / 0 | −13.10 | +4.41 | 0.00 | **−8.69** |

Monetary values are in DKK/day. Total absolute deviation sums upward and downward shifts. Gains and losses use unrounded inputs. A bound counts as active within (10^{-5}) kWh.

## Expensive purchases and the hour-20 export credit

At hour 12 the price is 5.41 DKK/kWh. C4 imports 2.10 kWh, exactly as under R, and pays **8.00 DKK more** than in R. C1 lowers its load and imports 1.10 kWh, but still pays **2.59 DKK more** than in R. C1_B combines the same 1.10 kWh load with 0.75 kWh of battery discharge, imports only 0.35 kWh, and pays **1.47 DKK less** than in R. C4_B also discharges 0.75 kWh, but its load remains 2.10 kWh. It imports 1.35 kWh and pays **3.94 DKK more** than in R. Over hours 10–14, C4's payments rise by **21.24 DKK** while C1_B's fall by **0.36 DKK**.

At hour 20, the 15.925516 DKK/kWh price coincides with zero load for all 16 members. All are at their load floor, nobody imports, and all batteries discharge 0.75 kWh without charging. C1 and C4 have zero exchange and zero payment in both R and DP+BB. C1_B and C4_B each export 0.75 kWh in both cases. Their BB credit of **11.94 DKK** exceeds their R credit of **1.58 DKK** by **10.37 DKK**. In the signed daily payment, this hour contributes **−57.0%** for C1_B and **−34.6%** for C4_B. The remaining asset owners earn 11.94 DKK if they have PV alone and 23.89 DKK if they have PV and a battery. The detailed CSV gives import, export, credit, battery operation, activity and the daily payment for each member. The signed ratio can exceed 100% in magnitude when purchases in other hours offset a credit. [All 16 members at hour 20](q2_ir_hour20_exposure.csv)

## What the optimality conditions explain

The daily energy requirement is active for all four members. In the replayed dual solution its multiplier is **3.41 DKK/kWh** for C4 and C4_B and **1.66 DKK/kWh** for C1 and C1_B. During hours 10–14, both load bounds are slack for C4 and C4_B. At hour 12, (x-omega=5.41-3.41=2.00) DKK/kWh, exactly C4's disutility slope. At that margin, the value of reducing load, after accounting for the daily energy requirement, equals the marginal disutility. A physical load bound does not prevent C4 from shifting at midday. For C1 and C1_B, the smaller disutility slope of 0.25 DKK/kWh lets the price signal move load to the lower bound in all five hours. At hour 12 that lower bound has a multiplier of **3.50 DKK/kWh** in the replay.

At hour 20 the active explicit load floor has a zero multiplier in this certificate, where the model also has an implicit nonnegative load bound. Both battery owners have a binding discharge limit with a multiplier of **13.81 DKK/kWh**. Their equal discharge and export credit cannot account for their different daily gains. C1_B gains **14.57 DKK/day** from redispatch at BB prices, enough to offset repricing and additional load disutility. C4_B gains **4.41 DKK/day** from redispatch while its reference schedule would cost **13.10 DKK/day** more at the BB prices. C1 shifts substantial load without a battery, but its **9.70 DKK/day** dispatch saving is also smaller than its adverse price effect.

## Evidence and limits

The LP replay verifies optimality of the **saved schedules** at the fixed prices, with maximum stationarity and complementarity residuals below (10^{-15}). For these four members, recorded load and net exchange together with the verified physical dispatch determine the battery schedules within tolerance. The exported duals are one valid certificate. Optimal schedules and dual allocations may be non-unique. The differences are measured at the saved prices and against R. The comparisons explain how the observed outcomes arise, but they do not establish that a disutility coefficient or battery alone determines profitability at other supporting prices.

**Report conclusion.** Community efficiency and individual rationality compare different quantities. The centralized benchmark assesses the combined operating and external grid costs. Each member's LP minimizes their own cost under the posted settlement. C4 chooses an optimal load response and still pays 23.13 DKK/day more than under R because the same load is repriced. C1_B benefits slightly because its lower-disutility load and battery operation allow enough savings at the posted prices to outweigh that repricing and the extra disutility. The high hour-20 price provides a common export credit to both battery owners. Their different costs come from the rest of the day.

[Hourly schedules and KKT diagnostics](q2_ir_focused_hourly.csv) · [Summary table](q2_ir_focused_summary.csv) · [Dispatch figure](figures/fig_q2_ir_focused_dispatch.pdf)
