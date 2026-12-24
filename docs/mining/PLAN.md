# Data mining project plan

**Project:** Interpretable dynamic and survival-based modelling for early sepsis warning (PhysioNet/CinC 2019)
**Course:** Data Mining and Statistical Modeling, Prof. Biljana Tojtovska Ribarski
**Team:** Borjan, Andrej, Martin
**Status:** see the [tracker](#12-status-tracker) at the end. It is the single source of truth for what is done.

This plan covers everything after data preparation. The data pipeline itself is described in [../PROJECT.md](../PROJECT.md).

**Contents**

1. [What we are trying to show](#1-what-we-are-trying-to-show)
2. [What we start from](#2-what-we-start-from)
3. [What the data already told us](#3-what-the-data-already-told-us)
4. [Design decisions](#4-design-decisions)
5. [Questions and expectations, written down before the results](#5-questions-and-expectations-written-down-before-the-results)
6. [Code, files and interfaces](#6-code-files-and-interfaces)
7. [Who does what](#7-who-does-what)
8. [Tasks, step by step](#8-tasks-step-by-step)
9. [Rules for using the test set](#9-rules-for-using-the-test-set)
10. [Order of work and dependencies](#10-order-of-work-and-dependencies)
11. [Risks](#11-risks)
12. [Status tracker](#12-status-tracker)
13. [Glossary](#13-glossary)

---

## 1. What we are trying to show

The course guide does not ask for a high score. It asks for a study that is statistically valid, correct in time, reproducible and well explained. Our paper will be a teaching case study with one main message:

> On this dataset, a large part of what looks like early detection of sepsis can come from how the data were collected, split and evaluated. A simple hazard model, built and checked carefully, lets us show where.

The study has four parts:

1. **An interpretable model we understand fully.** A discrete-time hazard model, with our own implementation of its likelihood, checked against a standard library and against simulated data with known answers.
2. **A prospective model.** A logistic regression for "sepsis label within the next 6 hours", the honest version of the question a clinician would ask.
3. **Five controlled pitfall experiments.** Four from the guide (cumulative-hazard leakage, row-level splitting, the missingness paradox, calibration and alarm timing) and one of our own: the ICU-time artefact ([§3](#3-what-the-data-already-told-us)).
4. **An evaluation of early-warning behaviour**, not only of classification.

What we will not claim: a state-of-the-art model, clinical usefulness, or that one model family is better than another.

---

## 2. What we start from

The export folder `exports/v1_<date>/` (from `sepsis run-all`) contains one row per patient-hour.

| Already done | Where |
|---|---|
| Patient-level 70/15/15 split, stratified by hospital and outcome | `meta_split_random` |
| Five patient-level folds inside the training patients | `meta_cv_fold` |
| Features built from current and past hours only, with an automated truncation test | `feat_*` |
| Official label and the utility of each possible prediction | `label_*` |
| Train-only medians and standard deviations | `train_reference_stats.parquet` |

**Missing for the course:** the two targets, the risk set, a small interpretable feature set, complete imputation, all models, the simulation, the pitfall experiments, the evaluation, the literature synthesis, the paper and the talk.

---

## 3. What the data already told us

These counts were computed on **2026-12-24** and shape the plan. Anything that relates the outcome to time or features uses **training patients only**. Task B2 reproduces them.

### 3.1 Event time

`T` is the ICU hour of the first positive `SepsisLabel`. Clinical onset is `T + 6`, because the challenge shifted the labels 6 hours ahead.

### 3.2 Events

| Split | Events, hospital A | Events, hospital B | Already positive at first record (A / B) |
|---|---|---|---|
| Train | 1,105 | 640 | 148 / 160 |
| Validation | 235 | 140 | 34 / 31 |
| Test | 247 | 139 | 21 / 32 |

- The training risk set (D3) has 1,038,175 patient-hours and **1,745 events**. Of these, 997 happen in the first 48 hours: 632 in A and 365 in B.
- The 6-hour window target has 907,255 eligible training rows and 9,780 positives (1.08%).
- Test has **386 events**. Differences between models will be uncertain, so every reported metric needs a confidence interval.

### 3.3 The ICU-time artefact

Training patients by the last hour in their record:

| Last recorded hour | A, septic | A, not septic | B, septic | B, not septic |
|---|---|---|---|---|
| 43 to 60 | 133 | 5,215 | 103 | 4,625 |
| 61 to 72 | 68 | 0 | 37 | 33 |
| 73 to 168 | 294 | 0 | 176 | 90 |
| after 168 | 88 | 6 | 51 | 22 |

- Records of non-septic patients almost never go past hour 60. The number of training records falls from 397 ending at hour 59 to 4 ending at hour 60.
- Records of septic patients end at most 9 hours after `T`, whenever `T` occurs.
- The hourly event rate therefore rises sharply:

| ICU hours | Events per 1,000 at-risk hours, A | B |
|---|---|---|
| 13 to 24 | 1.2 | 0.6 |
| 25 to 48 | 1.0 | 0.9 |
| 49 to 59 | 3.4 | 2.0 |
| 60 and later | about 14 to 18 | about 10 |

- **37% of all training events (641) happen at hour 60 or later.**
- The rule "alarm for everyone from hour 60" uses no medical information. In a first calculation on training patients it earned a normalised utility of about **0.27**. The best official challenge score was 0.360.

A patient still in the data at hour 65 is almost surely a future sepsis case. This comes from how the records were selected, not from sepsis.

**What is published about it**

- The organisers describe one length limit, for everyone: records longer than 2 weeks were cut to 2 weeks (Reyna et al. 2020). They do not mention a 60-hour limit for non-septic patients.
- Singh et al. (CinC 2019) noticed that almost all non-septic patients spent less than 60 hours in the ICU and suggested complications of sepsis as the reason.
- Morrill et al. (CinC 2019, the winners) report a cross-validated utility of **0.282 for a model using time only**, against 0.430 for their full model.

There is no pile-up of non-septic records at hour 59 or 60. That suggests long non-septic stays were left out, not shortened. We cannot confirm this from the data alone.

**Consequences**

- ICU time is an allowed predictor in the challenge, but part of its effect is artificial.
- The guide's ">48 hours" group mixes two very different periods, and even 49 to 59 is already raised.
- After hour 60, leaving the data depends on the outcome. That breaks the usual censoring assumption.
- If long non-septic stays are missing altogether, they are also missing from the early hours, so risk is overstated there too. We can describe this but not repair it.
- Thresholds tuned for utility may mostly learn to detect long stays. Every utility result is therefore compared with a time-only rule.

## 4. Design decisions

Each decision has an ID so the paper, code and commit messages can refer to it. Changes go in `docs/mining/DECISIONS.md` with a date and a reason.

### Targets and rows

**D1. Event time.** `T` is the first positive challenge label. In the paper we write "challenge-label onset". Clinical (Sepsis-3) onset is `T + 6`. Lead times are reported against both.

**D2. Window target.** `y6(t) = 1` if `t < T <= t + 6`, else 0.

- Rows with `t >= T` are excluded from training and from target-specific metrics: the question no longer makes sense there.
- For non-septic patients, the last 6 recorded hours are excluded, because their window is not fully observed.
- The rule treats the two groups differently, which slightly raises the apparent event rate. Sensitivity check: count those last 6 hours as 0, which gives the opposite extreme. (Removing the same rows for septic patients would change almost nothing: only 36 training rows.)

**D3. Hazard target.** `y(t) = 1` if `t = T`. Rows in the risk set satisfy `first_hour < t <= T`, or `first_hour < t <= last_hour` for non-septic patients.

*Why the first hour is excluded:* patients whose label is already positive in their first record are left out (D4). For everyone who remains, the event cannot be in the first row, by construction. Keeping those 27,929 certain zeros would bias the 0–6 baseline and every "never measured yet" coefficient, because almost nothing is measured in the first hour. First rows are valid for the window target and stay there.

**D4. Patients already positive at their first record** (426 overall) are left out of hazard training. They were never observed at risk. They stay in the scoring files, because the utility score covers every patient. Sensitivity check: include them together with all first rows.

**D5. Late entry.** 21.8% of records start after hour 1. The risk set handles this naturally: a patient is at risk only *after* the first recorded hour (D3).

**D6. Two analysis windows**, stored in the field `fit_window`.

- `full`: all hours, comparable with the challenge and the guide. Used for the utility score.
- `first48`: everyone is censored at hour 48, whatever happens later. Window-target rows need `t + 6 <= 48`. This **reduces** the artefact and is used to interpret coefficients. It does not remove it: long non-septic stays may be missing from the early hours as well. The coefficient table states this limitation.

`first48` models still have to write a prediction for every hour. From hour 49 they reuse the 25–48 baseline. Their metrics are computed only up to hour 48 (42 for 6-hour risks), on the same rows as the `full` model they are compared with. Their utility is not reported as a result.

**D7. Baseline groups.** 0–6, 7–12, 13–24, 25–48, 49–59 and 60+ hours. This is the guide's grouping with the last group split at the artefact. The logistic model uses the same groups.

**D7b. What the hazard model leaves out.** The hour is an arbitrary time unit; at most one event per hour is allowed; death and discharge are competing events that we cannot tell apart; censoring may depend on health; sampling is irregular. We name each limitation in the paper. For competing events we also show, once, how the cumulative incidence of sepsis differs from one minus the Kaplan–Meier curve when the end of a record is treated as a competing event.

### Features

**D8. A small feature set, chosen for clinical reasons and fixed before modelling.** Not selected by p-value or performance. 23 value features:

| Group | Features | Form | Count |
|---|---|---|---|
| Static | age, male, hours in hospital before ICU | age per 10 years; `log(1 + hours)`, negative durations set to 0 | 3 |
| Vital signs | heart rate, respiration, SpO2, mean arterial pressure (derived from SBP and DBP if missing), systolic pressure | last value | 5 |
| Temperature, last 24 h | degrees of the maximum above 37.5; degrees of the minimum below 36.5 | two one-sided terms | 2 |
| Trends | 6-hour change in heart rate, respiration, mean arterial pressure | difference of the same carried-forward series | 3 |
| Blood count | WBC above 12, WBC below 4, platelets | one-sided terms on the log scale; log | 3 |
| Organ function | creatinine, BUN, total bilirubin, lactate | log | 4 |
| Gas exchange, metabolism | FiO2, pH, glucose | last value; log for glucose | 3 |

- *One-sided terms:* both high and low temperature or white cell count are warning signs. One straight line would cancel them out.
- *Rolling features:* temperature is measured about every third hour, so the 24-hour extremes say more than the last value. Rolling means of the other vital signs are left out because they are strongly correlated with the last value and would make coefficients unreadable. LightGBM on all 262 features (D20) shows what this costs.
- Shock index and SOFA are not used together with their components, for the same reason.

**D9. Two feature strategies**, as in the guide:

- `values`: the 23 features above, imputed.
- `values_missingness`: plus 14 features. For lactate, WBC, creatinine, bilirubin, platelets and pH: `log(1 + hours since measured)`, set to −1 when never measured, and "never measured yet". Also the number of hours with a lab draw in the last 24 h and the number of vital signs measured this hour. "Measured this hour" is the same as 0 hours since, so it is not a separate feature.

With the baseline groups, that gives **29 and 43 coefficients** in the full window (6 groups) and **27 and 41** in the first 48 hours (4 groups). Events per coefficient:

| Training data | `values` | `values_missingness` |
|---|---|---|
| Full, both hospitals | 60 | 41 |
| First 48 h, both | 37 | 24 |
| First 48 h, A | 23 | 15 |
| First 48 h, B | 14 | 8.9 |

For models fitted per hospital we therefore use a small, fixed ridge penalty, equal to a `N(0, 1)` prior on standardised coefficients, in every arm. It is not tuned. Each coefficient table reports its events per coefficient.

**D10. Imputation.** Last value carried forward within the patient, up to the limits in `variable_catalog.csv` (6 h for heart rate, 48 h for creatinine). Whatever is still missing gets the training median. The guide describes carrying forward without a limit; we keep limits because a two-day-old heart rate says nothing about now. Sensitivity check: no limit.

**D11. Hours since last measurement.** If never measured: −1, plus a "never measured" indicator, as the guide advises. The −1 is assigned *after* taking the log, where all measured values are 0 or more, so it stays distinct. Standardisation follows.

**D12. Order of preprocessing.** Impute in original units, clip at the training 1st and 99th percentile, transform (log or one-sided), standardise. Binary features are not clipped. Everything is fitted on the training rows of that run and saved with the run. In cross-hospital runs it is fitted on the *training hospital only* and applied unchanged to the other.

**D13. Hospital and ICU unit are not inputs.** They are used only to split and to compare.

**D14. Unknown lab timing.** Lab values are placed in the hour given by the dataset. We cannot check whether that is when the sample was taken or when the result was available. This goes into the limitations.

### Models

| ID | Model | Target | Purpose |
|---|---|---|---|
| D15 | SIRS ≥ 2 rule | – | What simple bedside screening gives. Score = criteria met / 4; criteria that cannot be evaluated count as not met |
| D16a | "Alarm from hour h" rule | – | Utility without any patient information. h is chosen on validation |
| D16b | ICU-time groups only | both | Shows how much of a model comes from the artefact |
| D17 | Dynamic logistic regression | window | Prospective model |
| D18 | Discrete-time hazard, logit link | hazard | The centrepiece |
| D19 | Same, complementary log-log link | hazard | Grouped proportional hazards; link to the organisers' Weibull–Cox reference |
| D20 | LightGBM with (a) the same imputed features, (b) all 262 features with native missing values | window | How far the simple model is from a strong learner. Features for (b) are joined from the export by `patient_id, hour` |
| D21 | Bayesian hazard model | hazard | Uncertainty |

- **D22. Own implementation.** The hazard model is fitted with our own Newton–Raphson code, so we can explain each step. It must agree with `statsmodels` to at least 6 decimals.
- **D23. Standard errors.** For a correctly specified hazard model, each patient has at most one event and the ordinary standard errors are valid. For the window model they are not: neighbouring hours share almost the same window. We report patient-clustered standard errors for both, and show the ordinary ones for comparison.
- **D24. No tuning race.** LightGBM uses one modest, fixed configuration. The number of trees comes from cross-validation within the training patients.
- **D24b. No class weights and no resampling** in any model. Both would destroy calibration.
- **D25. From hazard to 6-hour risk without leakage.** Hold the patient's features at their values at hour `t`, move only the ICU-time group forward, and combine the six hazards. This is an approximation, and the result is called "frozen-covariate risk".

### Evaluation

**D26. Three row sets, never mixed.**

| Row set | Used for |
|---|---|
| Window-eligible rows (D2) | AUROC, AUPRC, Brier and calibration of the window target |
| Risk-set rows (D3) | The same metrics for the hazard target |
| All rows | Official utility, official AUROC/AUPRC against `SepsisLabel`, alarms |

**D27. Same-hour AUROC.** The ordinary AUROC compares a patient at hour 70 with another at hour 5, so ICU time alone scores well. We also compute AUROC only between patients at the *same* ICU hour and average over hours, weighted by the number of comparable pairs. A model based on ICU time only gets exactly 0.5. This is our main check on the artefact. Two notes: after hour 60 there are almost no non-septic patients to compare with, so it mainly describes the first 59 hours; and it is also reported within each hospital, because event rates differ.

**D28. Utility.** Always shown next to the "alarm from hour h" rule, and split by period (up to 48, 49–59, 60+). Computed with the official script, stored unchanged in `third_party/`. A fast version based on the exported per-hour utilities is used for thresholds and bootstrap, and must match the official one.

**D29. Alarms.** Two policies, both reported:

- *Hourly:* alarm in every hour with risk ≥ θ.
- *Latched:* once the alarm fires it stays on. This equals the hourly policy applied to the running maximum of the risk, which makes it cheap to compute.

θ is chosen to maximise validation utility, separately for each model and policy. The policy is also chosen on validation.

**D30. Alarm timing** is described by the first alarm of each patient.

- *Septic patients:* share with the first alarm in the rewarded window (12 hours before to 3 hours after clinical onset), too early, too late, or never; median lead time among those alarmed. All septic patients are in the denominator. Patients already positive at their first record cannot be warned in advance and are reported separately.
- *Non-septic patients:* share ever alarmed, false alarm hours per patient, and per patient-day.
- Because thresholds differ between models, we also compare models at the same alarm burden: 10% and 20% of non-septic patients alarmed.

**D31. Uncertainty.** 95% intervals from resampling *patients*, 1,000 times, with the same resamples for all models. Models are compared through the interval of their difference. These intervals describe uncertainty from the evaluated patients only: model and threshold are held fixed.

**D32. Reading validation results.** Thresholds are tuned on validation, so validation utility is slightly optimistic. The paper reports test results.

---

## 5. Questions and expectations, written down before the results

We write expectations down first, so that we cannot adjust the story afterwards. A wrong expectation is a result worth reporting.

| # | Question | Comparison | What we expect |
|---|---|---|---|
| Q1 | Does our code recover known coefficients? | Simulation, 1,000 repetitions | Yes, within the limits set in M3 |
| Q2 | How much does using future measurements inflate results? | Chained hazard with real future values vs the same model with frozen values, same rows | Clear AUROC and AUPRC gain for the leaky version, larger with missingness features |
| Q3 | Does row-level splitting inflate results? | Same model and features, only the split changes | Almost no inflation for logistic regression, large inflation for a flexible tree model |
| Q4 | Do missingness features travel between hospitals? | Train on A or B, test on A and B, with and without missingness features | Help within a hospital, help less or hurt across |
| Q5 | How much of performance is ICU time? | Time-only rule and model vs full model; ordinary vs same-hour AUROC; full vs first 48 h; utility by period | Time-only earns more than half of the full model's utility and falls to 0.5 at the same hour |
| Q6 | Does good ranking mean good alarms? | AUROC next to calibration, lead time and alarm burden | Models with similar AUROC differ in timing and burden |
| Q7 | How far is the logistic model from boosted trees? | Same features; all features | A small gap with the same features |
| Q8 | What does the Bayesian model add? | Posterior vs maximum likelihood on the same data | Nearly the same point predictions, plus usable uncertainty |

**Why Q3 is set up with two models.** A regression with 30 coefficients cannot memorise 40,000 patients, so a row-level split barely helps it. Showing only that would wrongly suggest that row-level splitting is harmless. A flexible model can recognise a patient through values that never change, such as age combined with the hours before ICU admission.

**Why Q4 needs four cells.** If a model trained on A does worse on B, B may just be harder. Comparing with a model trained *and* tested on B separates the two explanations.

---

## 6. Code, files and interfaces

### 6.1 Layout

```
src/sepsis_mining/        new package, separate from the pipeline
  config.py    runs.py    data.py      targets.py   features.py  preprocess.py
  hazard.py    models.py  risk.py      bayes.py     simulate.py
  utility.py   evaluate.py  alarms.py  predictions.py  pitfalls.py  plots.py  cli.py
configs/                  one YAML file per run
third_party/              official scoring script, unchanged, with its licence
notebooks/                EDA, simulation, models, pitfalls, evaluation (executed)
reports/tables, figures   small final results used by the paper (in git)
results/                  run records, predictions, models (not in git)
data/mining/<version>/    analysis table with metadata (not in git)
docs/mining/              this plan, decisions, how we work, variables, literature
paper/                    paper and slides
Makefile                  one command per stage
```

### 6.2 Analysis table

`data/mining/<version>/analysis.parquet`, one row per patient-hour, all patients, sorted by `patient_id, hour`.

| Column | Meaning |
|---|---|
| `patient_id`, `hour`, `hospital`, `split`, `cv_fold` | Identity and split |
| `T`, `first_hour`, `last_hour` | Event time (null if none) and record limits. **Never features** |
| `y_window`, `in_window` | Window target and whether the row is eligible (D2) |
| `y_hazard`, `in_risk` | Hazard target and whether the row is in the risk set (D3, D4) |
| `sepsis_label`, `u_pos`, `u_neg` | Official label and utilities |
| `x_*` | Raw features before imputation and scaling |

`metadata.json` next to it stores the export manifest hash, git commit, config and creation time. The version name includes a hash of the config and inputs, so an existing version is never overwritten. The metadata also holds the split seed and the hash of the raw-file manifest.

`data.py` never loads `meta_split_hospital_holdout`. Its validation and test parts contain all test patients of the main split, so using it would break our test-set rules. Hospital experiments use `split` crossed with `hospital`.

### 6.3 Prediction file: the contract between models and evaluation

`results/<run_id>/predictions.parquet`. **Every hour of every patient in the scored split must be present**, including rows not used in training. The writer refuses incomplete files.

| Column | Type | Note |
|---|---|---|
| `patient_id`, `hour` | text, int | Unique together |
| `true_label` | int | Official `SepsisLabel` |
| `predicted_risk` | float | Between 0 and 1, never missing |
| `risk_type` | text | `window_6h`, `hazard_1h`, `frozen_6h` or `rule` |
| `binary_alarm`, `threshold`, `policy` | int, float, text | From validation only |
| `model_name`, `feature_set`, `fit_window`, `split`, `run_id` | text | Traceability |

### 6.4 Run record

Each run writes its own `results/<run_id>/run.json` with: git commit, whether the working tree had uncommitted changes, full config and its hash, data version, seed, package versions, metrics, output paths and run time. `python -m sepsis_mining runs` collects them into one table.

### 6.5 Main functions, agreed in advance

```python
build_analysis_table(export_dir, cfg) -> pl.DataFrame            # Borjan
Preprocessor.fit(train_rows, spec) / .transform(rows) -> ndarray # Borjan
fit_hazard(X, y, names, link, clusters, ridge=0.0) -> HazardFit  # Andrej; baselines unpenalised
frozen_risk(fit, rows, K) / leaky_risk(fit, rows, K) -> ndarray  # Andrej
write_predictions(frame, run) / read_predictions(path)           # Martin
evaluate(predictions, table, policy, threshold) -> Metrics       # Martin
simulate_cohort(params, n, seed) -> pl.DataFrame                 # Martin
```

The simulator returns the *same columns* as the analysis table, so it exercises the real code and not a copy.

---

## 7. Who does what

Each area has an owner and a reviewer. The owner does the work and answers for it in the presentation. The reviewer reads the code or text, reruns it, and tries to find a mistake.

| Area | Owner | Reviewer |
|---|---|---|
| Data, targets, features, exploration, missingness and ICU-time experiments | **Borjan** | Andrej |
| Hazard, logistic, boosted and Bayesian models, leakage experiment | **Andrej** | Martin |
| Simulation, evaluation, utility, alarms, row-split experiment | **Martin** | Borjan |
| Literature | All, by paper | Next person in the list |
| Paper and talk | All, by section | All |

**Everyone** must be able to explain, without notes:

1. why the split is by patient;
2. the difference between the window target and the hazard;
3. where the likelihood of the hazard model comes from;
4. why the chained hazard with future values is leakage;
5. the ICU-time artefact;
6. what the utility score rewards.

> **Note on the first implementation.** Borjan asked Claude Code to implement the plan in one go, including tasks assigned to Andrej and Martin. Each owner still has to read, rerun and understand their part before it counts as reviewed, and the tracker has a separate column for that. Check the course rules on AI assistance and state its use in the paper.

---

## 8. Tasks, step by step

Format: **ID · title** (owner → reviewer; depends on). "Done when" is the acceptance test.

### Phase 1. Groundwork

**B1a · Environment** (Borjan → Andrej; none)

1. Pin Python 3.14 in `.python-version`: Python 3.15 breaks the locked Polars version.
2. Add a `mining` dependency group, package skeleton, `Makefile`, ignore rules for `results/`.
3. Run records and configs ([§6.4](#64-run-record)).

*Done when:* `make test` passes, and a dummy run writes a run record with every field of §6.4.

**B1b · Pipeline fixes** (Borjan → Andrej; none; does not block modelling)
Let the pipeline run on an empty database, and fix the `fact_measurement` build that took almost 7 hours. Cause: Postgres had no statistics on freshly built tables and compared every measurement with every patient.
*Done when:* a full dbt build passes in under 30 minutes.

**M0 · "How we work" note** (Martin → Borjan; B1a)
One page: branches and merging, run records, where data lives, how to add an experiment, who owns what, how to reproduce everything, how predictions are shared (GitHub release asset, since `results/` is not in git).
*Done when:* `docs/mining/HOW_WE_WORK.md` exists and its commands work.

### Phase 2. Get to know the data

**B2 · Exploration notebook** (Borjan → Andrej; B4)

1. Patient summary: hours, septic or not, `T`, hospital.
2. Counts of patients, hours, labels.
3. Hospital A vs B: prevalence, stay length, demographics, late entry, how often each variable is measured.
4. Missingness by variable, group and hospital; by hour of stay; before onset compared with patients at the same hour.
5. Distribution of `T`, stay length by outcome, event rate per hour (life table with intervals), cumulative incidence (D7b).
6. The ICU-time artefact, with one clear figure.
7. Trajectories of main variables before `T`, against non-septic patients *at the same ICU hour*.

Only counts of patients, hours and labels use all patients. Items 3 to 7 use training patients.
*Done when:* `notebooks/01_eda.ipynb` runs from top to bottom and its tables and figures are in `reports/`.

**B3 · Variable dictionary** (Borjan → Martin; B2)
For the 34 clinical variables and the demographics: what it measures, unit, normal range, how often observed at A and B, expected change before sepsis with a short reason, and how we use it.
*Done when:* `docs/mining/VARIABLES.md` covers all variables, with frequencies generated from data.

### Phase 3. Learn from earlier teams

**L1 · Read and record** (all; none)

| Reader | Papers |
|---|---|
| Borjan | Reyna et al. (overview); Singh et al. (missingness); npj Digital Medicine 2025 review |
| Andrej | Morrill et al. (signatures); Vollmer et al. (time-specific); Pimentel et al. (uncertainty-aware); Du et al. and Sadr et al. (trees and neural networks) |
| Martin | Zabihi et al.; Yang et al.; "Stronger Baseline Models" (arXiv 2409.12116); a counter-example with AUROC above 0.95 |

One row per paper: target, split, missingness, model, threshold, uncertainty, generalisation, and the lesson for us. Facts come from the paper itself. Anything we could not verify is marked "not verified", never guessed.
*Done when:* every paper has a row, and every cell has a fact or "not stated" / "not verified".

**M1 · Has the ICU-time artefact been described before?** (Martin → Borjan; L1)
First sources are in §3.3. Search for more and say how we searched.
*Done when:* a paragraph with sources is in `LITERATURE.md`.

**L2 · Synthesis** (Andrej → all; L1)
One to two pages by decision, not by team. It must cover: why the top scores (0.360 to 0.337) cannot be ranked; the failure on hospital C; what path signatures are; why "Bayesian optimization" is not Bayesian modelling; and what probably explains the paper with AUROC above 0.95, next to the review's evidence on external validation. It ends with a table that ties each Phase 7 experiment to one lesson.
*Done when:* all these points are in `docs/mining/LITERATURE.md`, with links.

### Phase 4. Prepare the data

**B4 · Targets and risk set** (Borjan → Andrej; B1a)
Implement D1 to D7 in `targets.py`.
*Tests:* hand-made patients covering: event in the middle, event at first record, event in the second record, no event, late entry, stay shorter than 6 hours, event exactly 6 and 7 hours ahead, censoring at 48.
*Done when:* tests pass and totals equal [§3.2](#32-events).

**B5 · Features and preprocessing** (Borjan → Andrej; B4)
Implement D8 to D13.
*Tests:* changing future rows does not change current features; changing validation rows does not change fitted medians or scales; no missing values after transformation; every feature has a dictionary entry.
*Done when:* tests pass, and `make features` creates a versioned table, its metadata and `reports/tables/feature_dictionary.csv`.

### Phase 5. Rehearse on synthetic data

**A1 · Hazard model code** (Andrej → Martin; B1a)
Likelihood, gradient, Hessian and Newton–Raphson for logit and cloglog; ordinary and patient-clustered standard errors; optional fixed ridge.
*Done when:* it agrees with `statsmodels` to 6 decimals for both links, the gradient matches a numerical derivative, and clustered errors match a reference implementation.

**M2 · Simulator** (Martin → Borjan; B4)
Returns the same columns as the analysis table, so the real targets, preprocessing, models and evaluation code run on it.

- 4,000 patients per repetition. Age `N(62, 16)`, limited to 18–100. `X1`, `X2`: autoregressive over hours (correlation 0.9), standard normal.
- `logit h = a + baseline(ICU-time group) + 0.8 X1 + 0.5 X2 + 0.03 (Age − 62)`. Two settings: `a = −5` as in the guide (about 1% per hour), and `a = −7`, close to the real rate.
- Baseline steps 0, −0.2, −0.4, −0.4 for the groups up to hour 48, then −0.2 and −0.2.
- Random discharge at 2.5% per hour from hour 8; 20% of patients enter late, by 1 to 5 hours.

**M3 · Recovery and breakage study** (Martin → Andrej; M2, A1; scenario 9 also needs B5 and E1)

| Scenario | What it checks |
|---|---|
| 1. Correct model, `a = −5`, 1,000 repetitions | Bias, standard errors, interval coverage, baseline groups |
| 2. Correct model, `a = −7` | The same at a realistic event rate |
| 3. Extra predictor with no effect, 1,000 repetitions | False positives |
| 3b. Predictors clipped at the 1st and 99th percentile, as on real data (D12) | How much clipping distorts coefficients. Some bias is expected |
| 4. Rows after the event left in | A wrong risk set is visible |
| 5. Predictors shifted one hour ahead | Future leakage is visible |
| 6. Values measured only now and then, carried forward | How imputation weakens coefficients |
| 7. Hidden differences between patients | Effect of an omitted predictor |
| 8a. Non-septic stays that reach hour 60 are dropped; 8b. they are cut at hour 60 | Which mechanism reproduces the real pattern: late jump in the event rate, no pile-up at 59/60 |
| 9. Whole pipeline: window target, logistic model, evaluation code, frozen 6-hour risk against the *true* 6-hour risk. The window model uses A1's fitting code | Broken targets, and the approximation error of D25 |

Scenarios 1 to 3 run without clipping, and standardised coefficients are converted back to original units before they are compared with the truth. Scenarios other than 1 and 3 use 100 to 200 repetitions.

*Gate (scenarios 1 and 3):* scenario 1 passes if, for each of the three coefficients, |bias| is below the larger of 5% of the coefficient and 2 Monte Carlo standard errors, coverage is between 92% and 98%, and the mean standard error is within 10% of the empirical standard deviation. Scenario 3 passes with 2–8% false positives. If the gate fails narrowly, look for a bug first, then rerun once with a new, recorded seed and log both results in `DECISIONS.md`. The limits are not loosened. **No real-data model is interpreted before the gate passes.**
*Done when:* the gate passes, and `notebooks/02_simulation.ipynb`, a recovery table, a true-vs-estimated plot and a note on what this does *not* validate exist.

### Phase 6. Models

**A2 · Dynamic logistic model** (Andrej → Martin; B5, A1, M3 gate)
Window target, both feature strategies, both fit windows, clustered standard errors, distribution of risk scores by outcome.
*Done when:* coefficient tables, score plot and validation prediction files exist.

**A3 · Hazard on real data** (Andrej → Martin; B5, A1, M3 gate)

1. Both strategies, both links, both fit windows.
2. Coefficient table: estimate, ordinary and clustered standard error, odds ratio, interval, one-sentence meaning, events per coefficient.
3. Baseline hazard by ICU-time group.
4. Hazard trajectories for 3 septic and 3 non-septic validation patients, chosen by random seed, not by how good they look.
5. Coefficients fitted separately per hospital, side by side.
6. Sensitivity checks: D2, D4, D10.

*Done when:* `notebooks/03_models.ipynb` runs, and its tables, figures and validation predictions exist.

**A4 · Boosted trees** (Andrej → Martin; B5, M3 gate). D20 and D24.
*Done when:* both variants have validation prediction files and a table against A2.

**A5 · Bayesian hazard model** (Andrej → Martin; A3)

1. 5,000 random training patients (about 175 events in the first 48 hours), 8 predictors: age, heart rate, respiration, mean arterial pressure, high temperature, creatinine, high WBC, lactate.
2. Priors: `N(0, 1)` for coefficients, `N(logit(event rate), 2²)` for baselines. Prior predictive check.
3. NUTS with 4 chains. Report R-hat, effective sample size, divergences, trace plots, posterior predictive checks.
4. Prior sensitivity: scale 0.5, 1 and 2.5.
5. Comparison with maximum likelihood on the same rows.
6. Uncertainty-aware alarm on the frozen 6-hour risk, computed for each draw: fire if more than 80% of draws exceed θ. This is the same as putting a threshold on the 20th percentile of the draws. We compare it with the posterior mean *at equal alarm burden*, so that only the use of uncertainty differs. The model is fitted on the first 48 hours, so this comparison uses hours up to 42. The guide's example threshold of 20% risk is too high for this event rate.

If sampling fails: simplify, then use a Laplace approximation and say so.
*Done when:* R-hat is below 1.01 and there are no divergences (or the fallback is documented), and all tables exist.

### Phase 7. Pitfalls

Each experiment changes **one** thing, names the lesson from L2 it illustrates, and ends with one figure, one table and one paragraph. *Done when*, for all five: those three exist and the numbers come from a run record.

**A6 · Cumulative-hazard leakage** (Andrej → Martin; A3). Q2.

- *Controlled comparison:* same fitted hazard, same rows, two risks: chained with real future rows, and frozen (D25).
- *The guide's comparison:* the leaky risk against the honest logistic model (D17) on the same rows. These differ in more than one respect, and we say so.
- If a record ends inside the window, the last available hazard is repeated, so the *length* of the record does not leak as well.

**M4 · Patient vs row split** (Martin → Borjan; A2, A4). Q3. Uses training and validation patients only and is **not** part of the test run.

1. Take the validation patients as evaluation patients E. Put each of their rows at random into E1 or E2.
2. Both arms are scored on exactly the same rows: E1.
3. *Honest arm:* N rows from patients outside E. *Leaky arm:* E2 plus rows from outside E, N rows in total.
4. Same settings, same fixed number of trees, same preprocessing recipe. Logistic regression and a flexible tree model; `y_window` and `SepsisLabel`.
5. Secondary, clearly labelled: the naive version, one random row split of everything.
6. Extra: score the honest model on a balanced 50/50 subset to show how that alone changes AUPRC.

**B6 · Missingness paradox** (Borjan → Andrej; A2, A4). Q4.

1. Train on A or B; test on A and B, giving four cells. Main split crossed with hospital.
2. Feature sets: `values`, `values_missingness`, and missingness features only. All include the ICU-time groups.
3. Logistic (fixed ridge) and boosted trees. **Imputed values in every arm**: with native missing values the tree would already see missingness in the `values` arm. A tree can still recognise the exact median, and we mention that.
4. Main number: the change in AUROC and same-hour AUROC from adding missingness features, within and across hospitals, with intervals. No comparison of AUPRC between test hospitals, because prevalence differs.
5. Check: subsample A to the number of events in B.
6. Context: 37% of records in A but only 6.5% in B start after hour 1, so "never measured yet" partly describes how records start.

**B7 · ICU-time artefact** (Borjan → Martin; A2, A3). Q5.
Time-only rule and model, model without time, full model; ordinary and same-hour AUROC; full window and first 48 hours; utility by period.

**M5 · Calibration and alarm timing** (Martin → Andrej; E2). Q6.
One honest model: calibration overall, by ICU-time group and by hospital, lead-time distribution, false alarms per patient. Two models at equal alarm burden.

### Phase 8. Evaluation

**E1 · Metrics library** (Martin → Borjan; B4)
Prediction file, official score, fast utility, AUROC, AUPRC, Brier and scaled Brier, calibration curve, intercept and slope, same-hour AUROC, alarm timing, patient bootstrap.
*Done when:* the fast utility equals the official script; same-hour AUROC of a time-only score is 0.5; no alarms give utility 0; the organisers' *best possible* predictions give 1. (Predicting `SepsisLabel` itself does not give 1, because the reward starts 6 hours before the label.)

**E2 · Validation results** (Martin → Andrej; A2 to A5, E1)
All models, thresholds and policies chosen.
*Done when:* the comparison table exists and the choices are committed in `configs/final.yaml`.

**E3 · Final test run** (Martin → all; E2 and every pitfall design)
One command, once, after `configs/final.yaml` is committed. Models are *not* refitted on training plus validation. See [§9](#9-rules-for-using-the-test-set).
*Done when:* prediction files exist for every model and hour, tables and plots are in `reports/`, each metric has a sentence on what it shows and hides, and the run is logged in `DECISIONS.md`.

### Phase 9. Paper and talk

**P1 · Paper**, about 10 to 14 pages, written in Markdown (`paper/paper.md`) and built with pandoc: to PDF through its Typst engine, and to DOCX.

| Section | Writer |
|---|---|
| 1. Problem and utility score | Borjan |
| 2. What earlier teams decided | Andrej |
| 3. Data, artefact, preparation | Borjan |
| 4. Hazard model: mathematics, coefficients, trajectories, limits (D7b) | Andrej |
| 5. Simulation | Martin |
| 6. Pitfalls | Borjan (missingness, time), Andrej (leakage), Martin (splitting, alarms) |
| 7. Evaluation | Martin |
| 8. Bayesian extension | Andrej |
| 9. Discussion, limitations, use of AI | All |

*Done when:* it builds with one command, and every number can be found in `reports/tables`.

**P2 · Slides**, 12 to 15, with speaker notes. Each person presents what they own.
*Done when:* `paper/slides.pptx` exists and every slide has notes.

**P3 · Final repository check** (all)
Fresh clone, run every stage, compare the tables with the committed ones. Upload the prediction files as a release asset.
*Done when:* the tables match and the README explains how to reproduce them.

## 9. Rules for using the test set

1. Models, features, thresholds and policies are chosen on training and validation patients.
2. The evaluation code refuses to score the test split unless the config says `final: true`.
3. Pitfall experiments are developed on validation patients. Their final numbers come from the same single test run. Exception: M4 deliberately puts evaluation patients into training, so it uses training and validation patients only.
4. If a bug is found after the test run, we fix it, rerun everything, and record both the bug and the old numbers in `DECISIONS.md`.
5. The first full run, including E3, is done by Claude Code at Borjan's request before the team has reviewed the code. If the review finds a mistake that changes results, rule 4 applies.
6. Counting patients and events in the test split is allowed. Looking at features against outcomes there is not.

One limitation: the pipeline's cleaning rules and features were designed earlier by the same team on the same training patients. Nothing was fitted on test patients.

---

## 10. Order of work and dependencies

```
B1a ─► B4 ─► B5 ─┐
  │     ├─► B2 ─► B3
  │     ├─► E1   │
  │     └─► M2 ─► M3 (gate) ─► A2, A3, A4 ─► A5, A6, M4, B6, B7 ─► E2 ─► M5 ─► E3 ─► P1 ─► P2 ─► P3
  ├─► A1 ────────┘
  └─► M0
B1b (independent)      L1 ─► M1, L2 (independent)
```

| Week | Borjan | Andrej | Martin |
|---|---|---|---|
| 1 | B1a, B1b, B4 | L1, hazard theory, A1 | L1, M0 |
| 2 | B2, B5, L1 | A1, L1 | E1, M2 |
| 3 | B2, B3, review A1 | L2 | M3, M1 |
| 4 | review M3 | A2, A3 | E1, review A1 |
| 5 | B6 | A3, A4 | M4 |
| 6 | B7 | A5, A6 | E2, M5 |
| 7 | paper | paper | E3, paper |
| 8 | slides, P3 | slides, P3 | slides, P3 |

We do not have a deadline yet. If time is short, drop work in this order: Bayesian model, extra simulation scenarios, LightGBM on all features. Do not drop the hazard model, simulation scenarios 1 and 3 or the evaluation.

---

## 11. Risks

| Risk | What we do |
|---|---|
| Hidden leakage | Tests on future rows; suspicious results (AUROC above 0.9) are investigated before they are believed |
| Memory (1.5M rows) | Load only needed columns, 32-bit floats, drop the raw frame early |
| Too few test events | Patient-level intervals; careful wording |
| Many comparisons | Main questions fixed in [§5](#5-questions-and-expectations-written-down-before-the-results); everything else is called exploratory |
| Sampling too slow | Small sample, few predictors, fallback agreed in A5 |
| Nobody understands generated code | Owner review column in the tracker; the six questions in [§7](#7-who-does-what) |
| Wrong facts about papers | Only what the source says; "not verified" otherwise |

---

## 12. Status tracker

"Implemented" means code or text exists and its tests pass. "Owner reviewed" is ticked by the owner only.

| Task | Owner | Implemented | Owner reviewed |
|---|---|---|---|
| B1a Environment | Borjan | ☑ | ☐ |
| B1b Pipeline fixes | Borjan | ☑ | ☐ |
| M0 How we work | Martin | ☑ | ☐ |
| B2 Exploration notebook | Borjan | ☑ | ☐ |
| B3 Variable dictionary | Borjan | ☑ | ☐ |
| L1 Paper table | All | ☑ | ☐ |
| M1 Artefact in the literature | Martin | ☑ | ☐ |
| L2 Synthesis | Andrej | ☑ | ☐ |
| B4 Targets and risk set | Borjan | ☑ | ☐ |
| B5 Features and preprocessing | Borjan | ☑ | ☐ |
| M2 Simulator | Martin | ☑ | ☐ |
| M3 Recovery and breakage study | Martin | ☑ | ☐ |
| A1 Hazard model code | Andrej | ☑ | ☐ |
| A2 Dynamic logistic model | Andrej | ☑ | ☐ |
| A3 Hazard on real data | Andrej | ☑ | ☐ |
| A4 Boosted trees | Andrej | ☑ | ☐ |
| A5 Bayesian model | Andrej | ☑ | ☐ |
| A6 Cumulative-hazard leakage | Andrej | ☑ | ☐ |
| M4 Patient vs row split | Martin | ☑ | ☐ |
| B6 Missingness paradox | Borjan | ☑ | ☐ |
| B7 ICU-time artefact | Borjan | ☑ | ☐ |
| M5 Calibration and alarms | Martin | ☑ | ☐ |
| E1 Metrics library | Martin | ☑ | ☐ |
| E2 Validation results | Martin | ☑ | ☐ |
| E3 Final test run | Martin | ☑ | ☐ |
| P1 Paper | All | ☑ | ☐ |
| P2 Slides | All | ☑ | ☐ |
| P3 Final repository check (prediction files still to be uploaded as a release) | All | ☑ | ☐ |

---

## 13. Glossary

| Term | Meaning |
|---|---|
| Hazard | Chance that the event happens in this hour, given it has not happened yet |
| Risk set | Patient-hours in which the event could still happen |
| Censoring | We stop observing a patient before the event, so we only know it had not happened by then |
| Window target | Will the label turn positive within the next 6 hours? |
| Leakage | Using information that would not be available at prediction time |
| Calibration | Among hours given a 2% risk, does the event follow in about 2%? |
| Same-hour AUROC | Ranking quality among patients at the same ICU hour |
| Latched alarm | An alarm that stays on after it first fires |
| Alarm burden | How often non-septic patients are alarmed |
