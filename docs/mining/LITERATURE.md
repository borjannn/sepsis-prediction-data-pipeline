# What earlier teams did, and what we take from it

Tasks L1, L2 and M1 of the [plan](PLAN.md). Read on 2026-12-24.

**How to read this page.** Facts come from the papers themselves. "Not stated" means we looked in the paper and did not find it. "Not verified" means we could not open the source. Each reader still has to check their papers.

Links to the CinC papers follow the pattern `https://physionet.org/files/challenge-2019/1.0.0/papers/CinC2019-XXX.pdf`, with the three-digit number from the table.

## 1. Paper by paper

Scores are the official normalised utility on the hidden test data: hospital A / B / C, then all together.

| Paper | Target | Split | Missing values | Model | Threshold | Test utility A / B / C / all | Lesson for us |
|---|---|---|---|---|---|---|---|
| Reyna et al. 2020, organisers ([doi](https://doi.org/10.1097/CCM.0000000000004145)) | `SepsisLabel`, moved 6 h ahead of clinical onset | Public A and B; hidden A, B and C (24,819 patients) | – | Weibull–Cox reference | – | – | Ranking on A and B says almost nothing about C: correlation of team utilities is −0.03 (A, C) and 0.01 (B, C) |
| Morrill et al., CinC 014 | Regression on the utility gain of an alarm | 5 folds, by patient, stratified | Forward fill, measurement counts | LightGBM with path signatures | Maximises utility on training data | – / – / – / **0.360** (1st) | **Time alone reached 0.282** in their cross-validation, against 0.430 for the full model |
| Du et al., CinC 423 | Label, positives weighted 40:1 | 3 and 10 folds, by patient | Mean, 34 missing flags | Gradient-boosted trees, depth 4 | Not stated | 0.409 / 0.396 / −0.042 / 0.345 (2nd) | Works at the known hospitals, worse than silence at a new one |
| Zabihi et al., CinC 238 | Label | 5 folds | Interpolation, mean, missingness sequences | 5 XGBoost models | Not stated | 0.422 / 0.395 / −0.146 / 0.339 (3rd) | The authors themselves say missingness "represents human behavior" and needs caution |
| Singh et al., CinC 280 | Label moved 3 h | Cross-validation | None: masks only | XGBoost, 5 h window | Tuned | 0.401 / 0.407 / −0.094 / 0.337 | Saw that almost all non-septic patients stay under 60 h |
| Yang et al., CinC 020 | Label, downsampled | Local test set | Forward fill, 62 missingness features | 5 XGBoost models | 0.522, tuned on part of the hidden data through submissions | 0.430 / 0.422 / −0.048 / 0.364 (unofficial) | "Bayesian optimization" here means tuning settings, not Bayesian inference |
| Vollmer et al., CinC 029 | Label | 60/20/20 by patient | Forward fill, flags, 6 to 48 h windows | XGBoost; separate models by time | 0.035 | No official score; own test 0.394 | Models per time period did worse than one global model that sees ICU time |
| Pimentel et al., CinC 209 | Label | 70/15/15 by record | Missingness feeds a second model of uncertainty | Two boosted models | Separate recalibration set | Not tested on C; own validation 0.412 | Uncertainty used for the alarm: 0.412 against 0.399 for one model |
| Sadr et al. ([programme page](https://www.cinc.org/2019/Program/accepted/423.html)) | Not verified | Not verified | Not verified | Compares linear discriminant analysis, logistic regression and a small neural network | Not verified | Not verified | Only the abstract was available |
| Wolfrath et al. 2024 ([arXiv 2409.12116](https://arxiv.org/abs/2409.12116)) | – | – | – | Argues for simple, strong baselines | – | – | "Top five highest scoring teams all achieved a negative utility" at the new hospital |
| Wang et al. 2025, review ([doi](https://doi.org/10.1038/s41746-025-01587-1), abstract only) | – | 91 studies | – | – | – | – | Median utility falls from 0.381 internally to **−0.164** externally |
| Khoushabar and Ghafariasl 2024 ([arXiv 2407.08107](https://arxiv.org/abs/2407.08107)) | `SepsisLabel` | **80/20 "using the train_test_split tool"**; no mention of patients | Variables with many gaps removed | Random forest, XGBoost, decision tree, ensemble | Not stated | AUROC **0.96** on their own test set | Our counter-example, see section 5 |

## 2. The best scores cannot be ranked

The first four official and unofficial scores lie between 0.337 and 0.364. We found no confidence interval for them in the papers. Our own patient-level intervals on a test set of about 6,000 patients are far wider than that gap (see `reports/tables/test_models.csv`). The hidden set is larger, 24,819 patients, so its intervals are narrower, but a difference of 0.01 to 0.02 is still not a finding we would rely on.

What these teams had in common matters more: boosted trees, and features describing *when* something was measured. The three that describe their alarm threshold (Morrill, Singh, Yang) tuned it for the utility.

**Path signatures** (Morrill et al.) summarise the shape of several curves over a window: how far each one moved, and in which order they moved. "Heart rate rose *before* blood pressure fell" gives another number than the reverse. In their ablation, signatures raised cross-validated utility from 0.418 to 0.430. The original 40 variables gave 0.389.

**"Bayesian optimization"** (Yang et al.) searches model settings efficiently. The model it tunes is ordinary XGBoost. A Bayesian *model*, as in our section on the hazard, gives a distribution for each coefficient and each risk.

## 3. Hospital C

Every top team lost at the hospital nobody had seen: −0.042, −0.146, −0.094 and −0.048. Below zero means that never raising an alarm would have been better. Ranking patients survived better than alarming on them: Singh et al. still had AUROC 0.805 at C, with utility −0.094. The ranking was fine and the threshold was not. This is why we report calibration and alarm burden next to AUROC, and why we compare hospitals.

## 4. Has the ICU-time artefact been described before? (M1)

**What we found**

- Singh et al. wrote in 2019 that almost all patients without sepsis spent less than 60 hours in the ICU, 37 on average against about 60 for septic patients. They suggest complications of sepsis as the reason.
- Morrill et al. reported the consequence without discussing the cause: a model that sees only time reaches utility 0.282.
- Khoushabar and Ghafariasl describe earlier work that trains separate models below and above 56 hours.
- The organisers describe a cut at two weeks for everybody and nothing at 60 hours.

**What we did not find.** None of these papers says that long non-septic stays are missing from the public data, or measures how much of the utility comes from it.

**What we add.** Complications alone would give a gradual change. The records of non-septic patients stop within a single hour. Our simulation (`reports/tables/simulation_long_stays.csv`) compares two explanations: long non-septic stays were *left out*, or they were *cut* at hour 60. Only the first gives the pattern in the data: no pile-up of records at hour 59, and an event rate that already rises between hours 49 and 59.

**How we searched.** We read the papers in the table and ran a few web searches combining "PhysioNet 2019 sepsis" with "ICU length of stay", "60 hours", "artifact", "selection bias", "censoring", "time-only model" and "ICULOS". This was not a systematic review, so we write "we did not find", not "nobody has noticed".

## 5. Why some papers report 0.96 or more

Khoushabar and Ghafariasl use the same public data, one row per patient-hour. Their text describes four steps:

1. undersample the rows until both classes are balanced;
2. split the rows 80/20 with `train_test_split`, which splits rows unless told otherwise;
3. keep age, hours in hospital before the ICU, and ICU hour among the inputs;
4. predict `SepsisLabel`, which stays positive until the record ends.

Neighbouring hours of one patient then land on both sides of the split. We repeated these steps on our training and validation patients (`reports/tables/validation_recipe.csv`):

| Random forest, balanced rows | AUROC |
|---|---|
| Rows split at random | **0.966** |
| Same, using only age, hours before ICU and ICU hour | 0.904 |
| Patients split | **0.793** |

Three variables that say nothing about infection reach 0.90, because together they nearly identify the patient. This is our reading of the paper's text, not a rerun of its code, so it shows a sufficient explanation and not a proof. The same paper cites a study with accuracy and AUROC of 0.98 on the same data; we could not open that one.

The review of 91 studies points the same way: the stricter the validation, the lower the numbers.

## 6. Which of our experiments tests which lesson

| Lesson from the papers | Our experiment |
|---|---|
| Very high scores can come from splitting rows | Patient split against row split, and the recipe above (M4) |
| Missingness helps, but describes hospital habits | Four train/test combinations of A and B (B6) |
| Good at A and B, worse than silence at C | The same experiment, plus calibration by hospital (B6, M5) |
| Time alone gets most of the utility | Time-only rule and model, same-hour AUROC (B7) |
| "6 hours ahead" can hide future values | Chained hazard with real future rows (A6) |
| Small gaps between top scores | Intervals for every number (E2, E3) |
