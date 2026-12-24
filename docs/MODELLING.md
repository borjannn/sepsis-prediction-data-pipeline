# Modelling: early sepsis warning

What was tried, what it scored on patients no model had seen, and what the scores do and do not mean. Code: `src/sepsis_mining/`. The data and its preparation are described in [PROJECT.md](PROJECT.md).

## Main findings

1. **Best models:** LightGBM on the challenge label (utility 0.427, AUROC 0.854). An ensemble of four models is no better (0.430).
2. **The interpretable hazard model** reaches utility 0.338 and AUROC 0.791, and its probabilities are well calibrated.
3. **Knowing only how long the patient has been in the ICU already scores utility 0.285.** The hazard model adds about 0.05 to that and the best model about 0.14.
4. **Models lose a lot at another hospital.** LightGBM falls from AUROC 0.868 (trained at B) to 0.809 (trained at A) on the same hospital B patients.
5. **Splitting by row instead of by patient lifts AUROC from 0.806 to 0.992.** That number is false.

## How overfitting was controlled

| Step | Patients used |
|---|---|
| Fit the model and all preprocessing | Training, CV folds 1–4 |
| Early stopping | Training, CV fold 5 |
| Alarm threshold, choice of settings, finalists | Validation |
| Reported results | Test: 6,048 patients, 234,678 hours |

- The split is the project's own patient split. The rebuilt data matches the documented patient and row counts exactly.
- The finalists and the ensemble recipe were fixed before the test patients were scored.
- Stronger regularisation of LightGBM cut its AUROC on training patients from 0.932 to 0.878 and left validation unchanged (0.845 and 0.846).
- Validation and test agree for every finalist (utility differs by at most 0.05), so tuning on validation did not inflate the results.
- Three random seeds of the best model gave validation utilities between 0.422 and 0.425.

## Results on the test patients

![Challenge utility by model](figures/test_utility.png)

| Model | AUROC train | AUROC val | AUROC test (95% CI) | AUPRC | Utility (95% CI) | AUROC, onset within 6 h |
|---|---|---|---|---|---|---|
| Ensemble | – | 0.842 | 0.854 (0.841–0.868) | 0.135 | 0.430 (0.391–0.471) | 0.808 |
| LightGBM, challenge label | 0.878 | 0.846 | 0.854 (0.840–0.869) | 0.140 | 0.427 (0.392–0.463) | 0.804 |
| LightGBM, utility regression | 0.882 | 0.828 | 0.843 (0.830–0.858) | 0.139 | 0.421 (0.383–0.454) | 0.797 |
| GRU, challenge label | 0.879 | 0.819 | 0.832 (0.817–0.847) | 0.125 | 0.396 (0.354–0.434) | 0.772 |
| LightGBM, 6 h window | 0.830 | 0.806 | 0.832 (0.817–0.847) | 0.100 | 0.395 (0.352–0.435) | 0.831 |
| XGBoost, 6 h window | 0.841 | 0.803 | 0.830 (0.815–0.844) | 0.097 | 0.383 (0.340–0.424) | 0.832 |
| Random forest, 6 h window | 0.841 | 0.800 | 0.820 (0.804–0.836) | 0.094 | 0.368 (0.324–0.404) | 0.822 |
| Hazard, logit link | 0.772 | 0.783 | 0.791 (0.770–0.811) | 0.091 | 0.338 (0.295–0.378) | 0.771 |
| Hazard, cloglog link | 0.772 | 0.783 | 0.791 (0.770–0.811) | 0.091 | 0.338 (0.296–0.378) | 0.770 |
| Logistic, 6 h window | 0.758 | 0.770 | 0.784 (0.763–0.805) | 0.088 | 0.320 (0.277–0.362) | 0.774 |
| ICU time only | 0.658 | 0.656 | 0.675 (0.648–0.699) | 0.048 | 0.285 (0.243–0.325) | 0.716 |
| SIRS / qSOFA rule | 0.644 | 0.658 | 0.652 (0.633–0.671) | 0.033 | 0.077 (0.051–0.104) | 0.607 |

Intervals come from resampling patients 300 times. AUROC and AUPRC use the challenge label. The last column uses only hours before the label turns positive, so it measures true early warning.

**The target matters as much as the model.** Training on the challenge label gives the best utility, partly because the label stays positive after onset, and those hours are easier to recognise. For warning *before* onset, the 6 h window models are better (0.83 against 0.80).

These utilities are on held-out patients from hospitals A and B. The official challenge scores also include a hidden third hospital, so the two are not comparable.

## The hazard model

The model estimates the chance that the label turns positive in the current hour, given that it has not yet. It is a logistic regression on the risk set, with ICU time in groups as the baseline and predictors standardised on training patients. Logit and complementary log-log links give the same results because the hourly event rate is only 0.17%.

Largest effects with intervals clear of 1 (odds ratio per standard deviation):

| Predictor | Odds ratio |
|---|---|
| ICU hours 49+ (against hours 13–24) | 7.21 |
| ICU hours 1–6 (against hours 13–24) | 2.87 |
| ICU hours 7–12 (against hours 13–24) | 1.56 |
| Heart rate, latest | 1.32 |
| Hours with a lab draw in the last 24 h | 1.30 |
| Respiratory rate, 24 h mean | 1.21 |
| Lowest mean arterial pressure in 24 h | 0.84 |
| Hours since temperature was measured | 1.14 |
| Blood urea nitrogen, latest | 1.12 |

The directions fit the clinical picture: fast heart rate, fast breathing and low blood pressure raise the risk. These are associations, not causes. Related predictors (such as latest and average heart rate) share their effect, so single coefficients should be read with care. The strong effect after 48 hours partly reflects who is still in the ICU by then.

The fitting code was first tested on 20,000 simulated patients with known coefficients. It recovered them and matched `statsmodels`.

## Pitfalls, demonstrated

### Splitting by row
Same rows, same model, same 80/20 ratio, trained without the test patients:

| Split | AUROC | AUPRC |
|---|---|---|
| By patient | 0.806 | 0.095 |
| By row | 0.992 | 0.886 |

Published results above 0.95 on this dataset should be checked for this first.

### Chaining hazards with real future data
Predicting onset within 6 h on validation patients:

| Risk score | Logistic hazard | Tree hazard |
|---|---|---|
| Hazard now (honest) | 0.777 | 0.807 |
| Chained, today's values frozen (honest) | 0.779 | – |
| Chained, real future values (**leak**) | 0.795 | 0.829 |

The leak adds about 0.02 AUROC. That is small enough to go unnoticed, which is what makes it dangerous.

### Moving to another hospital

![AUROC when trained at the same or the other hospital](figures/cross_hospital.png)

| LightGBM features | A→A | A→B | B→B | B→A |
|---|---|---|---|---|
| All | 0.448 | 0.328 | 0.425 | 0.323 |
| Physiology and ICU time | 0.448 | 0.315 | 0.385 | 0.346 |
| Measurement habits and ICU time | 0.416 | 0.295 | 0.348 | 0.310 |

*Challenge utility on test patients; A→B means trained at A, tested at B.*

- Every LightGBM version loses AUROC when it moves, by 0.05 to 0.08. The simpler hazard model loses less (0.01 to 0.04) but starts lower.
- A model that sees **no clinical values**, only what staff measured and when, reaches AUROC 0.82 at home. Much of the signal is clinician behaviour.
- The brief expects models without measurement features to transfer better. **This was not confirmed here:** the physiology model was slightly worse from A to B and slightly better from B to A, and the intervals overlap. Trees can still see which values are missing, so this version is not completely free of measurement habits.
- Choosing a new threshold at the new hospital changed utility by less than 0.02. The loss is in the ranking, not the threshold.

### Calibration and alarms

![Predicted against observed risk](figures/calibration.png)

Predicted and observed risks agree closely for both models. That does not make the alarms good:

| Model | Septic patients alarmed before onset | Non-septic patients alarmed | Alarmed patients who are septic |
|---|---|---|---|
| LightGBM, challenge label | 88% | 38% | 16% |
| LightGBM, utility regression | 80% | 30% | 18% |
| Hazard, logit link | 79% | 42% | 13% |

About five in six alarmed patients never develop sepsis. The median first alarm comes 28 to 31 hours before onset, far earlier than the 12 hours the challenge rewards, so many of these are general "high-risk patient" alarms rather than detection of developing sepsis. No model here is ready for clinical use.

## Limits

- The label turns positive 6 hours before clinical onset. "Before onset" above means clinical onset; the model targets use the label.
- Patients whose label is positive from their first hour are left out of the hazard and 6 h window training, but they are scored.
- The GRU got three rounds of adjustment on validation, after a batching flaw was fixed. A larger search might improve it.
- All cross-hospital results use two hospitals. They cannot show what happens at a third.
- The features are a Polars version of the dbt models, tested for look-ahead. They were checked against the documented counts, not value by value against the warehouse export.

## Reproduce

```powershell
uv sync --extra dev --extra mining
python -m sepsis_mining.download     # 255 MB from PhysioNet, no database needed
python -m sepsis_mining.data         # features, labels, splits
python -m sepsis_mining.run --model hazard_logit lgbm_window
python -m sepsis_mining.pitfalls
python -m sepsis_mining.evaluate     # needs all finalist runs
python -m sepsis_mining.figures
```

Regularised LightGBM runs (`reg2`) add this (Windows PowerShell quoting):

```
--tag reg2 --params '{\"num_leaves\":8,\"min_data_in_leaf\":2000,\"lambda_l2\":100,\"feature_fraction\":0.3}'
```

Each run writes `results/runs/<run>.json` with its settings, seed, data hash and git commit, and `results/predictions/<run>.parquet` with a score for every validation and test hour. All finalist and cross-hospital runs reported here come from commit `00eefe6`. They were run twice and gave identical results. Earlier exploratory runs, such as the unregularised LightGBM and the first GRU versions, have an empty commit field.

## Sources

- Reyna et al. (2020), *Early Prediction of Sepsis From Clinical Data: The PhysioNet/Computing in Cardiology Challenge 2019*. [PubMed](https://pubmed.ncbi.nlm.nih.gov/31939789/)
- Wolfrath et al. (2024), *Stronger Baseline Models*. Reports the winner's cross-validated AUROC of 0.868 and negative utility for all top-five teams at the third hospital. [arXiv:2409.12116](https://arxiv.org/abs/2409.12116)
- *A methodological systematic review of validation and performance of sepsis real-time prediction models*, npj Digital Medicine (2025). Median utility falls from 0.381 in internal to −0.164 in external validation. [Record](https://doaj.org/article/15a56ad099d34d879357b0dc70dd0823)
