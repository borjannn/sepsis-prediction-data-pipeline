# Decision log

What changed after the plan was written, and why. Newest first. The design decisions themselves (D1 to D32) are in the [plan](PLAN.md#4-design-decisions).

| Date | What | Why |
|---|---|---|
| 2026-12-24 | Added an experiment that was not planned: the recipe "balance the rows, split them at random, fit a random forest" (`validation_recipe.csv`). Exploratory. | Reading arXiv 2407.08107 for task L1 showed that its text describes these steps. It uses training and validation patients only. |
| 2026-12-24 | Added the model "Logistic, values + missingness, no ICU time" before the validation run. | Task B7 needs it. |
| 2026-12-24 | The missingness experiment uses 100 trees in every cell. | A fixed number keeps the cells comparable. Cross-validation chose 74 and 79 trees for the two main models with these features. |
| 2026-12-24 | Per-hospital coefficients use the scaling of the pooled model. | Otherwise "one standard deviation" would mean something else in each hospital. |
| 2026-12-24 | The simulation gate passed on its first full run (seed 2026). No rerun was needed. | Task M3. |

## Test runs

None yet. The test split is locked until `configs/final.yaml` says `final: true`.
