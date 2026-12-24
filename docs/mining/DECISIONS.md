# Decision log

What changed after the plan was written, and why. Newest first. The design decisions themselves (D1 to D32) are in the [plan](PLAN.md#4-design-decisions).

| Date | What | Why |
|---|---|---|
| 2026-12-24 | Slides are built with python-pptx and native charts. | Charts stay editable, and their numbers come from `reports/tables`. |
| 2026-12-24 | `bayes_fit.csv` was written from the stored record of the final Bayesian run, not from a new run. The code now writes it itself. | The paper quotes a number that was only in the run record. |
| 2026-12-24 | Added an experiment that was not planned: the recipe "balance the rows, split them at random, fit a random forest" (`validation_recipe.csv`). Exploratory. | Reading arXiv 2407.08107 for task L1 showed that its text describes these steps. It uses training and validation patients only. |
| 2026-12-24 | Added the model "Logistic, values + missingness, no ICU time" before the validation run. | Task B7 needs it. |
| 2026-12-24 | The missingness experiment uses 100 trees in every cell. | A fixed number keeps the cells comparable. Cross-validation chose 74 and 79 trees for the two main models with these features. |
| 2026-12-24 | Per-hospital coefficients use the scaling of the pooled model. | Otherwise "one standard deviation" would mean something else in each hospital. |
| 2026-12-24 | The simulation gate passed on its first full run (seed 2026). No rerun was needed. | Task M3. |

## Test runs

| Date | Run | Unlocked in commit | Notes |
|---|---|---|---|
| 2026-12-24 | `20261224T023654_test_3ca4`, plus one run per experiment (`test_leakage`, `test_missingness`, `test_time_artefact`, `test_calibration_study`, `test_alarm_study`) | `121cdcc` | First and only run. Nothing was changed after seeing the results. |
| 2026-12-24 | `alarm_study` once more | – | `test_lead_time.csv` now also lists patients with an early and a late label separately. Same models, thresholds and curves; only the table got more rows. |
| 2026-12-24 | Full test run repeated in a fresh clone | – | Only to check that it reproduces (task P3). Every test table was identical. |

The split was locked again afterwards. To reproduce the test tables, set `final: true` in `configs/final.yaml` and run `make test-run`.

**What did not hold up.** On validation patients, missingness features raised the AUROC of the logistic model in hospital A by 0.020 (0.004 to 0.037). On test patients the gain was 0.006 (−0.008 to 0.020). The paper reports the test result.

## Reproducibility check (P3)

On 2026-12-24 the repository was cloned into an empty folder, installed with `uv sync`, and its tables were deleted. All stages were then run again from the exported dataset, on the same machine. 41 of 42 tables came out identical to the committed files. The last one, `bayes_fit.csv`, held the same values with other rounding; its format is now fixed.

The end-to-end pipeline test (`pytest -m e2e`), which cuts patient records short to prove that no feature uses the future, passed too.

Not covered: another computer or processor type, and rebuilding the export from the raw files.
