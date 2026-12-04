### Question 3 scenario data

Run `python export_q3_scenarios.py` from the repository root to regenerate the base 10-day training set and both wider-range sets. The script calls the same generator as the Q3 experiments.

Each CSV has one row per joint scenario. The first column is the scenario ID and the other 16 columns contain the dimensionless profile exponent for each member. For each hour, the member's reference load is its maximum load multiplied by the hourly base profile factor raised to that exponent.

| Profile range | Sample | Seed | File under results/base/d1/ |
|---|---|---:|---|
| 0.8 to 1.2 | Training, 10 days | 1 | Q3/q3_scenarios_seed1_N10_theta.csv |
| 0.8 to 1.2 | Test, 100 days | 100 | Q3/q3_scenarios_seed100_theta.csv |
| 0.6 to 1.4 | Training, 5 days | 1 | Q3_theta0.6-1.4/q3_scenarios_seed1_N5_theta.csv |
| 0.6 to 1.4 | Test, 100 days | 100 | Q3_theta0.6-1.4/q3_scenarios_seed100_N100_theta.csv |

The base training sets of 2, 3 and 5 days use the first 2, 3 and 5 rows of the base 10-day set, respectively.
