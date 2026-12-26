# Modelling: early sepsis warning

What was tried, what it scored on patients no model had seen, and what the scores do and do not mean. Code: `src/sepsis_models/`. The data and its preparation are described in [PROJECT.md](PROJECT.md).

This is a second study, written separately from the [main data mining study](mining/PLAN.md) and its paper (`src/sepsis_mining/`). Both use the same patient split, but features, targets, training rows and thresholds differ, so scores from the two should not be compared row by row. The test patients were scored in both studies, and more than once in this one. The commits named below are from before the package was renamed from `sepsis_mining` to `sepsis_models`.

## Main findings

1. **Best models:** LightGBM on the challenge label and an ensemble of four models tie on the test patients (utility 0.427, AUROC 0.85).
2. **About half of that utility comes from how the records end, not from the patients' condition.** Non-septic records almost never run past 60 hours; a third of septic ones do. On the first 48 hours only, the best utility is about 0.22. Training on the first 48 hours only gives the same (0.224). See [record length](#the-length-of-the-record-gives-the-answer-away) and [48-hour training](#training-on-the-first-48-hours-only).
3. **The interpretable hazard model** reaches utility 0.338 and AUROC 0.789, and its probabilities are well calibrated. On the first 48 hours its utility is 0.098.
4. **Models lose a lot at another hospital.** LightGBM falls from AUROC 0.868 (trained at B) to 0.809 (trained at A) on the same hospital B patients. In the first 48 hours, a model trained at B has almost no value at A (utility 0.029 against 0.207).
5. **Splitting by row instead of by patient lifts AUROC from 0.806 to 0.992.** That number is false.
6. **The hazard model can be improved without giving up readability.** In the first 48 hours its test utility rises from 0.093 to 0.158, against 0.224 for LightGBM. See [a better hazard model](#a-better-hazard-model).
7. **At a new hospital, a new threshold is not enough.** The model has to learn from about 4,000 local patients with known outcomes. See [using a model at a new hospital](#using-a-model-at-a-new-hospital).
8. **A wide search did not beat the 48-hour LightGBM.** New features, 48 tuning trials and a model average looked better in cross-validation, but the gain in utility was not confirmed on validation patients. See [a wider search](#a-wider-search-and-what-survived).
9. **An LSTM does no better than the GRU, and both stay behind LightGBM.** Fed the raw hours instead of the hand-built features, the LSTM gets worse. See [LSTM against GRU](#lstm-against-gru).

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
- Validation and test agree for every finalist (utility differs by less than 0.05), so tuning on validation did not inflate the results.
- Three random seeds of the best model gave validation utilities between 0.422 and 0.425.

## Results on the test patients

![Challenge utility by model](figures/test_utility.png)

| Model | AUROC train | AUROC val | AUROC test (95% CI) | AUPRC | Utility (95% CI) | AUROC, onset within 6 h |
|---|---|---|---|---|---|---|
| Ensemble | – | 0.841 | 0.853 (0.840–0.868) | 0.135 | 0.427 (0.387–0.468) | 0.807 |
| LightGBM, challenge label | 0.878 | 0.846 | 0.854 (0.840–0.869) | 0.140 | 0.427 (0.392–0.463) | 0.804 |
| LightGBM, utility regression | 0.882 | 0.828 | 0.843 (0.830–0.858) | 0.139 | 0.421 (0.383–0.454) | 0.797 |
| GRU, challenge label | 0.879 | 0.819 | 0.832 (0.817–0.847) | 0.125 | 0.396 (0.354–0.434) | 0.772 |
| LightGBM, 6 h window | 0.830 | 0.806 | 0.832 (0.817–0.847) | 0.100 | 0.395 (0.352–0.435) | 0.831 |
| XGBoost, 6 h window | 0.841 | 0.803 | 0.830 (0.815–0.844) | 0.097 | 0.383 (0.340–0.424) | 0.832 |
| Random forest, 6 h window | 0.841 | 0.800 | 0.820 (0.804–0.836) | 0.094 | 0.368 (0.324–0.404) | 0.822 |
| Hazard, logit link | 0.772 | 0.781 | 0.789 (0.767–0.809) | 0.090 | 0.338 (0.298–0.378) | 0.767 |
| Hazard, cloglog link | 0.772 | 0.781 | 0.789 (0.767–0.809) | 0.090 | 0.338 (0.298–0.378) | 0.767 |
| Logistic, 6 h window | 0.758 | 0.770 | 0.784 (0.763–0.805) | 0.088 | 0.320 (0.277–0.362) | 0.774 |
| ICU time only | 0.658 | 0.656 | 0.675 (0.648–0.699) | 0.048 | 0.285 (0.243–0.325) | 0.716 |
| SIRS / qSOFA rule | 0.644 | 0.658 | 0.652 (0.633–0.671) | 0.033 | 0.077 (0.051–0.104) | 0.607 |

Intervals come from resampling patients 300 times. AUROC and AUPRC use the challenge label. The last column uses only hours before the label turns positive, so it measures true early warning.

**The target matters as much as the model.** Training on the challenge label gives the best utility, partly because the label stays positive after onset, and those hours are easier to recognise. For warning *before* onset, the 6 h window models are better (0.83 against 0.80).

These utilities are on held-out patients from hospitals A and B. The official challenge scores also include a hidden third hospital, so the two are not comparable.

## The length of the record gives the answer away

![Record length, sepsis rate and false alarms by hour](figures/record_length.png)

| Training patients | Records over 60 h, hospital A | Records over 60 h, hospital B |
|---|---|---|
| Non-septic | 0.0% | 1.1% |
| Septic | 35.5% | 33.0% |

Real ICU stays do not all end by hour 60, so this looks like a product of how the dataset was assembled. Whatever the cause, 83% of training patients still in the data at hour 61 are septic, against 7% of all patients. The rate of new sepsis labels jumps from about 0.1% to 1.2% per hour, and any model that knows the ICU time can use it. Patient-level splitting does not help, because the same pattern is in every split.

To see how much this matters, the same predictions and thresholds were scored again on the first 48 recorded hours of each test patient:

| Model | Utility, all hours | Utility, first 48 h (95% CI) | AUROC, all hours | AUROC, first 48 h |
|---|---|---|---|---|
| Ensemble | 0.427 | 0.218 (0.154 to 0.278) | 0.853 | 0.822 |
| LightGBM, challenge label | 0.427 | 0.216 (0.152 to 0.273) | 0.854 | 0.822 |
| LightGBM, utility regression | 0.421 | 0.208 (0.156 to 0.258) | 0.843 | 0.806 |
| GRU, challenge label | 0.396 | 0.200 (0.124 to 0.259) | 0.832 | 0.810 |
| LightGBM, 6 h window | 0.395 | 0.179 (0.119 to 0.238) | 0.832 | 0.794 |
| XGBoost, 6 h window | 0.383 | 0.156 (0.107 to 0.196) | 0.830 | 0.794 |
| Random forest, 6 h window | 0.368 | 0.134 (0.070 to 0.185) | 0.820 | 0.775 |
| Hazard, logit link | 0.338 | 0.098 (0.054 to 0.136) | 0.789 | 0.724 |
| Logistic, 6 h window | 0.320 | 0.070 (0.009 to 0.115) | 0.784 | 0.718 |
| ICU time only | 0.285 | 0.012 (0.001 to 0.026) | 0.675 | 0.529 |
| SIRS / qSOFA rule | 0.077 | 0.008 (-0.032 to 0.047) | 0.652 | 0.641 |

- "ICU time only" falls from 0.285 to 0.012: nearly all of its apparent skill was record length.
- The other models keep a real but much smaller benefit, and their order stays about the same.
- The thresholds were tuned on whole stays. Tuning them for the first 48 hours could raise these utilities somewhat.
- The challenge scores all hours, so scores published on this dataset may contain the same effect.

This was found after the test patients had been scored. It changed how the results are read, not which models were chosen.

## Training on the first 48 hours only

The section above only re-scored existing models. Here fitting, early stopping and the alarm threshold all use the first 48 recorded hours, so the models cannot learn from late record length. All scores are on the first 48 hours.

| Model | Utility val | Utility test (95% CI) | AUROC test (95% CI) |
|---|---|---|---|
| LightGBM, challenge label | 0.227 | 0.224 (0.167 to 0.276) | 0.822 (0.804–0.842) |
| LightGBM, utility regression | 0.204 | 0.215 (0.153 to 0.262) | 0.811 (0.792–0.830) |
| Ensemble | 0.203 | 0.211 (0.146 to 0.270) | 0.818 (0.799–0.836) |
| LightGBM, challenge label, no ICU time | 0.214 | 0.206 (0.142 to 0.263) | 0.817 (0.799–0.837) |
| GRU, challenge label | 0.186 | 0.195 (0.131 to 0.251) | 0.796 (0.774–0.816) |
| LightGBM, 6 h window | 0.118 | 0.185 (0.128 to 0.238) | 0.803 (0.782–0.823) |
| Hazard, logit link | 0.094 | 0.089 (0.040 to 0.130) | 0.733 (0.707–0.758) |
| Logistic, 6 h window | 0.093 | 0.076 (0.025 to 0.120) | 0.722 (0.693–0.749) |
| SIRS / qSOFA rule | 0.021 | 0.018 (0.003 to 0.032) | 0.641 (0.615–0.666) |
| ICU time only | 0.000 | 0.000 (0.000 to 0.000) | 0.524 (0.500–0.549) |
| LightGBM, challenge label (trained on all hours, threshold retuned) | 0.209 | 0.218 (0.166 to 0.267) | 0.822 (0.803–0.841) |
| Hazard, logit link (trained on all hours, threshold retuned) | 0.092 | 0.098 (0.054 to 0.136) | 0.724 (0.696–0.752) |

Paired differences on the same test patients (95% CI):

| Comparison | Utility | AUROC |
|---|---|---|
| LightGBM: trained on 48 h minus trained on all hours | +0.006 (-0.011 to +0.024) | -0.000 (-0.005 to +0.006) |
| Hazard: trained on 48 h minus trained on all hours | -0.010 (-0.035 to +0.010) | +0.008 (-0.002 to +0.017) |
| LightGBM: without ICU time minus with it | -0.017 (-0.032 to -0.003) | -0.004 (-0.008 to -0.001) |
| LightGBM minus hazard model | +0.135 (+0.090 to +0.171) | +0.089 (+0.067 to +0.112) |

- **Training on 48 hours made no measurable difference.** The models trained on all hours had already learned what the early hours offer. Their late advantage was simply added on top.
- **The early signal is not the ICU clock.** Without ICU time LightGBM loses very little, and ICU time alone is worth nothing here (utility 0.000, AUROC 0.52).
- **LightGBM is clearly better than the interpretable hazard model** in the early hours, by about 0.13 utility.
- A utility near 0.22 is the more honest estimate of what these models can do for a new patient at the same hospitals.

Other features still depend on how long the patient has been observed, such as counts over the last 24 hours, so the version without ICU time is not completely free of it. Non-septic records also start ending faster after about hour 36, so a small part of the record-length effect remains inside the 48 hours.

### At the other hospital

| Utility / AUROC | A→A | A→B | B→B | B→A |
|---|---|---|---|---|
| LightGBM | 0.207 / 0.800 | 0.134 / 0.763 | 0.219 / 0.829 | 0.029 / 0.711 |
| LightGBM, no ICU time | 0.206 / 0.800 | 0.126 / 0.755 | 0.220 / 0.826 | 0.032 / 0.713 |
| Hazard | 0.100 / 0.717 | 0.087 / 0.706 | 0.063 / 0.701 | 0.045 / 0.643 |

With record length out of the way, the loss at another hospital is much larger. **LightGBM trained at B is worth almost nothing at A (utility 0.029, against 0.207 when trained at A).** In the all-hours scores this was hidden, because record length works as a clue at both hospitals. This is the closest these two hospitals come to the collapse that the challenge teams saw at the third one.

The settings, finalists and comparisons were chosen on validation and committed before this scoring. The same test patients had been used before for the all-hours results, so this is their second use. Three seeds of the best model gave validation utilities from 0.204 to 0.227, so differences of 0.02 between models mean nothing.

## A better hazard model

Can the interpretable model catch up in the first 48 hours? Each step below adds one readable thing. The scores are five-fold cross-validation on training patients only.

| Model | Coefficients | Utility | AUROC |
|---|---|---|---|
| Hazard model so far | 39 | 0.061 | 0.695 |
| + curves instead of straight lines | 100 | 0.076 | 0.718 |
| + "not measured" flags | 130 | 0.096 | 0.736 |
| + 19 more variables (**chosen**) | 200 | 0.124 | 0.756 |
| + 9 interactions | 209 | 0.125 | 0.757 |
| LightGBM on the same hazard target | – | 0.131 | 0.770 |
| Chosen design, challenge label as target | 203 | 0.174 | 0.782 |
| LightGBM on the challenge label | – | 0.191 | 0.800 |

- **Curves, flags and more variables double the utility.** Interactions add nothing worth their complexity.
- **Most of the remaining gap to LightGBM is the target, not the shape of the model.** LightGBM trained on the hazard target is hardly better than the readable model. The hazard target has one positive hour per patient; the challenge label stays positive after it, and the utility score rewards alarms there.

The chosen design was then fitted on all training patients, with the threshold from validation, and scored on the test patients (first 48 hours):

| Model | Utility (95% CI) | AUROC (95% CI) | Non-septic patients alarmed |
|---|---|---|---|
| Hazard, current | 0.093 (0.044 to 0.137) | 0.733 (0.708–0.759) | 35% |
| Hazard, improved | 0.158 (0.109 to 0.202) | 0.783 (0.758–0.803) | 35% |
| Same design, challenge label | 0.184 (0.124 to 0.235) | 0.799 (0.775–0.818) | 36% |
| LightGBM, challenge label | 0.224 (0.167 to 0.276) | 0.822 (0.804–0.842) | 31% |

| Difference, same patients | Utility (95% CI) | AUROC (95% CI) |
|---|---|---|
| Hazard, improved minus hazard, current | +0.065 (+0.034 to +0.098) | +0.049 (+0.029 to +0.070) |
| Same design, challenge label minus hazard, improved | +0.026 (-0.004 to +0.053) | +0.016 (+0.007 to +0.027) |
| LightGBM, challenge label minus same design, challenge label | +0.040 (+0.016 to +0.064) | +0.023 (+0.012 to +0.034) |

The improved hazard model closes about half of the gap to LightGBM. Its hourly probabilities stay calibrated on average (0.11% predicted and observed).

Two cautions. With 200 coefficients the model is read as curves, variable by variable, and no longer as one odds ratio each. And many of its clearest effects describe care, not physiology: time in hospital before the ICU, and whether calcium or FiO2 was ever measured. Such effects may not hold elsewhere.

## Using a model at a new hospital

LightGBM and the earlier hazard model were trained at one hospital and adapted with patients of the other. Scores are for LightGBM on the other hospital's test patients, first 48 hours, utility / AUROC. "±" is the spread over three random draws of local patients.

| What is adapted | Needs local outcomes | A→B | B→A |
|---|---|---|---|
| Nothing | – | 0.134 / 0.763 | 0.029 / 0.711 |
| Alarm rate as at home, all patients | no | −0.022 / 0.763 | 0.065 / 0.711 |
| Features rescaled, all patients | no | 0.074 / 0.756 | 0.082 / 0.735 |
| Both of these, all patients | no | −0.022 / 0.756 | 0.112 / 0.735 |
| New threshold, all patients | yes | 0.161 / 0.763 | 0.062 / 0.711 |
| Correction trees, 250 patients | yes | 0.092 ± 0.040 / 0.772 | 0.016 ± 0.022 / 0.722 |
| Correction trees, 1,000 patients | yes | 0.155 ± 0.052 / 0.799 | 0.104 ± 0.008 / 0.741 |
| Correction trees, 4,000 patients | yes | 0.211 ± 0.009 / 0.823 | 0.143 ± 0.006 / 0.772 |
| New model from 250 local patients only | yes | −0.019 ± 0.040 / 0.660 | −0.004 ± 0.006 / 0.593 |
| New model from 1,000 local patients only | yes | 0.036 ± 0.051 / 0.742 | 0.115 ± 0.036 / 0.730 |
| New model from 4,000 local patients only | yes | 0.185 ± 0.011 / 0.815 | 0.190 ± 0.012 / 0.790 |
| New model from all local patients | yes | 0.242 / 0.834 | 0.208 / 0.802 |

- **Moving the alarm threshold does not solve it.** The gain is small, and for B→A it cannot be told apart from zero. The model ranks the new patients worse, and a threshold cannot change a ranking.
- **Methods without local outcomes are not safe.** Rescaling and copying the alarm rate help from B to A and do harm from A to B. Without outcomes nobody could know which case they are in.
- **Learning from local outcomes does solve it, and takes about 4,000 patients.** With that many, a new local model does about as well as a corrected one. With 1,000, results depend a lot on which patients are drawn. With 250 nothing works reliably.
- For the hazard model no method gave a clear gain in both directions.

Both experiments were developed on training patients, and the choices were committed (`905ce29`) before the test patients were scored. These patients had already been used for the earlier results in this document. The correction trees and the local models use fixed settings that were not tuned.

## A wider search, and what survived

Can other targets, features, alarm rules, models or settings beat the 48-hour LightGBM? Everything was tried with five-fold cross-validation on training patients. The main candidate was fixed in commit `485d2fb` and then checked once on validation patients. **The test patients were not used in this round.**

### Cross-validation on training patients

| What was tried | Utility | Difference to the first row, 95% CI | AUROC | Non-septic patients alarmed when 70% of septic are caught |
|---|---|---|---|---|
| LightGBM, settings used so far | 0.182 | – | 0.797 | 27% |
| Hours weighted by their value in the score | 0.180 | -0.010 to +0.006 | 0.798 | 27% |
| + patient compared with themselves (129 features) | 0.193 | +0.002 to +0.018 | 0.797 | 28% |
| + hospital and unit as well | 0.194 | +0.002 to +0.022 | 0.801 | 27% |
| XGBoost, all features | 0.196 | +0.004 to +0.023 | 0.800 | 27% |
| CatBoost, all features | 0.176 | -0.019 to +0.007 | 0.788 | 28% |
| GRU, all features | 0.136 | -0.065 to -0.029 | 0.769 | 33% |
| LightGBM tuned, best of 48 trials | 0.204 | +0.009 to +0.035 | 0.806 | 27% |
| Tuned LightGBM + XGBoost + CatBoost, averaged (**main candidate**) | 0.206 | +0.012 to +0.034 | 0.805 | 26% |

Two other networks with the same features, causal convolutions and a small transformer, reached 0.127 and 0.096. They were not tuned.

### The check on validation patients

Models were fitted, and thresholds chosen, on training patients only.

| Model | Utility | Difference to the first row (95% CI) | AUROC | Difference (95% CI) |
|---|---|---|---|---|
| LightGBM, settings used so far | 0.227 | – | 0.808 | – |
| The same, average of five fits | 0.219 | -0.007 (-0.020 to +0.005) | 0.809 | +0.001 (-0.002 to +0.004) |
| + new features, average of five | 0.220 | -0.007 (-0.025 to +0.011) | 0.814 | +0.005 (+0.000 to +0.010) |
| + tuned, average of five | 0.221 | -0.006 (-0.029 to +0.018) | 0.817 | +0.009 (+0.002 to +0.016) |
| XGBoost, average of five | 0.215 | -0.012 (-0.030 to +0.007) | 0.813 | +0.005 (-0.000 to +0.011) |
| CatBoost, average of five | 0.208 | -0.018 (-0.043 to +0.008) | 0.804 | -0.004 (-0.012 to +0.004) |
| **Main candidate** | 0.226 | -0.001 (-0.021 to +0.020) | 0.815 | +0.007 (+0.001 to +0.013) |

- **The gain in utility was not confirmed.** Cross-validation promised +0.023; validation shows no difference, with an interval of about ±0.02.
- **The gain in ranking was confirmed, and it is small** (AUROC +0.007).
- The comparison is somewhat hard on the candidates. The first row uses settings and a random seed that had looked best on these same validation patients earlier, and averaging five of its fits already lowers it to 0.219. That may explain part of the missing gain, not turn it into a proven one.

### Alarm rules

Each rule reads only the patient's scores so far. The plain threshold gives 0.194.

| Rule | Utility | Difference to the plain threshold, 95% CI |
|---|---|---|
| Two high hours in a row | 0.181 | -0.018 to -0.009 |
| Three high hours in a row | 0.166 | -0.035 to -0.021 |
| Mean of 3 hours | 0.182 | -0.017 to -0.008 |
| Smoothed, fast | 0.190 | -0.010 to +0.000 |
| Smoothed, slow | 0.170 | -0.034 to -0.016 |
| React to a rise | 0.189 | -0.010 to -0.001 |
| Half now, half highest so far | 0.173 | -0.031 to -0.011 |
| Stay on after the first alarm | 0.098 | -0.114 to -0.076 |
| Second model on the score's path | 0.193 | -0.007 to +0.006 |

No rule is better. The features already contain the last hours, so the score has little left to gain from its own past.

### Why it is hard to go further

- **Missed patients do not look ill yet.** In the hour their label starts, the median heart rate of missed septic patients is 89 and their median SIRS count is 1. Caught patients have a heart rate of 98 and a lower blood pressure.
- **One in five septic patients (266 of 1,315) is already labelled in the first ICU hour.** Nobody can warn those early.
- **More patients help, less and less.** With 10%, 25%, 50% and 100% of the training patients the utility is 0.080, 0.145, 0.180 and 0.194.

## LSTM against GRU

Does an LSTM do better than the GRU, and can it learn the patient's history from the raw hours by itself? The two networks are the same except for the cell. Each was given two kinds of input:

- **Hand-built features:** the ones the trees get, with rolling windows, trends and scores.
- **Raw hours:** each value only in the hour it was measured, a flag for what was measured, and the hours since the last measurement. Age, gender, time in hospital before the ICU and the ICU hour are added to both.

All numbers are means of three seeds on **validation patients**. The test patients were not scored in this round. Thresholds were chosen on the same validation patients, as for the other models here, so the utilities are slightly optimistic for every row.

| Model | Utility, first 48 h (95% CI) | AUROC, first 48 h | Utility, whole stay (95% CI) | AUROC, whole stay |
|---|---|---|---|---|
| LightGBM | 0.217 (0.156 to 0.269) | 0.809 | 0.424 (0.375 to 0.465) | 0.846 |
| GRU, hand-built features | 0.183 (0.125 to 0.231) | 0.793 | 0.355 (0.312 to 0.396) | 0.815 |
| LSTM, hand-built features | 0.178 (0.116 to 0.234) | 0.797 | 0.352 (0.310 to 0.392) | 0.811 |
| GRU, raw hours | 0.155 (0.105 to 0.209) | 0.760 | 0.350 (0.307 to 0.388) | 0.805 |
| LSTM, raw hours | 0.145 (0.093 to 0.195) | 0.753 | 0.305 (0.264 to 0.347) | 0.780 |

"First 48 h" models were also trained on the first 48 hours only. Paired differences in utility on the same patients (95% CI):

| Comparison | First 48 h | Whole stay |
|---|---|---|
| LSTM minus GRU, hand-built features | -0.005 (-0.025 to +0.015) | -0.002 (-0.014 to +0.010) |
| LSTM minus GRU, raw hours | -0.010 (-0.029 to +0.006) | -0.044 (-0.063 to -0.022) |
| LSTM: raw hours minus hand-built features | -0.033 (-0.067 to +0.008) | -0.047 (-0.074 to -0.020) |
| LSTM, hand-built features, minus LightGBM | -0.039 (-0.073 to -0.009) | -0.071 (-0.093 to -0.046) |

- **With the hand-built features the cell makes no difference.** The intervals are narrow and include zero.
- **The LSTM did not learn the history better than we built it by hand.** On raw hours its AUROC is lower in both columns (by 0.044 and 0.031, both intervals clear of zero).
- **LightGBM stays ahead of the LSTM**, in the first 48 hours as well.
- **The networks were not tuned for this comparison.** Size, learning rate and dropout are the ones that were adjusted earlier for the GRU on hand-built features, which favours that version. A search might help the LSTM, above all on raw hours.

The intervals cover the choice of patients. The seeds of one model differ by up to 0.03 in utility. The LSTM may train for 40 epochs instead of 15: on raw hours three of its runs were still improving when they were cut off, and were repeated (whole-stay utility 0.302 before, 0.305 after). All other runs had already stopped by themselves.

Code: `src/sepsis_models/sequence.py`. Runs come from commit `14bd755`, the three repeated ones from `c32eeef`.

## The hazard model

The model estimates the chance that the label turns positive in the current hour, given that it has not yet. It is a logistic regression on the risk set, with ICU time in groups as the baseline and predictors standardised on training patients. Logit and complementary log-log links give the same results because the hourly event rate is only 0.17%.

Largest effects with intervals clear of 1 (odds ratio per standard deviation):

| Predictor | Odds ratio |
|---|---|
| ICU hours 49+ (against hours 13–24) | 7.23 |
| ICU hours 1–6 (against hours 13–24) | 3.27 |
| ICU hours 7–12 (against hours 13–24) | 1.54 |
| Heart rate, latest | 1.33 |
| Hours with a lab draw in the last 24 h | 1.25 |
| Respiratory rate, 24 h mean | 1.21 |
| Lowest mean arterial pressure in 24 h | 0.83 |
| Hours since temperature was measured | 1.14 |
| Blood urea nitrogen, latest | 1.13 |

The directions fit the clinical picture: fast heart rate, fast breathing and low blood pressure raise the risk. These are associations, not causes. Related predictors (such as latest and average heart rate) share their effect, so single coefficients should be read with care. The strong effect after 48 hours comes from the length of the records (section above), not from a real rise in risk. Because the last time group starts at hour 49 while the jump in the data comes near hour 60, 98% of patients who reach hour 49 are alarmed at that moment.

### Rehearsal on simulated patients

[notebooks/06_models_simulation.ipynb](../notebooks/06_models_simulation.ipynb) simulates stays from known coefficients and sends them through the project's own label and model code. Over 400 runs every coefficient was recovered, with 94–96% of the 95% intervals containing the truth.

The rehearsal also found a mistake in our own pipeline. Patients already positive in their first hour are excluded, but the first hours of all other patients were kept, although no event could occur there. That lowered the estimated risk for ICU hours 1–6 (odds ratio 2.87 instead of 3.27). It was fixed and all models were rerun. The scores barely changed (hazard AUROC 0.791 before, 0.789 after).

### Individual patients

![Risk trajectories of six randomly drawn validation patients](figures/trajectories.png)

[notebooks/07_models_patient_trajectories.ipynb](../notebooks/07_models_patient_trajectories.ipynb) follows single validation patients hour by hour. On average, septic patients already have 1.4 times the risk of other patients at the same ICU hour 36 hours before onset, and the gap widens only in the last few hours. The model recognises high-risk patients more than it detects a developing onset. About one in five septic patients gets the first alarm 1 to 12 hours before onset.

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
| Hazard now (honest) | 0.775 | 0.808 |
| Chained, today's values frozen (honest) | 0.779 | – |
| Chained, real future values (**leak**) | 0.794 | 0.826 |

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
| Hazard, logit link | 77% | 40% | 13% |

About five in six alarmed patients never develop sepsis. The median first alarm comes 28 to 31 hours before onset, far earlier than the 12 hours the challenge rewards, so many of these are general "high-risk patient" alarms rather than detection of developing sepsis. No model here is ready for clinical use.

## Limits

- The label turns positive 6 hours before clinical onset. "Before onset" above means clinical onset; the model targets use the label.
- Patients whose label is positive from their first hour are left out of the hazard and 6 h window training, but they are scored.
- The GRU got three rounds of adjustment on validation, after a batching flaw was fixed. A larger search might improve it.
- All cross-hospital results use two hospitals. They cannot show what happens at a third.
- The features are a Polars version of the dbt models, tested for look-ahead. They were checked against the documented counts, not value by value against the warehouse export.

## Reproduce

```powershell
uv sync --extra dev --extra models
python -m sepsis_models.download     # 255 MB from PhysioNet, no database needed
python -m sepsis_models.data         # features, labels, splits
python -m sepsis_models.run --model hazard_logit lgbm_window
python -m sepsis_models.pitfalls
python -m sepsis_models.evaluate     # needs all finalist runs
python -m sepsis_models.figures
python -m sepsis_models.run --model hazard_logit --max-hours 48   # first 48 hours only
python -m sepsis_models.early        # needs all 48-hour runs
python -m sepsis_models.flexible cv100 curves+flags+extra   # cross-validation, one step
python -m sepsis_models.flexible final                      # needs the 48-hour LightGBM run
python -m sepsis_models.adapt final B A                     # from hospital B to A
python -m sepsis_models.personal                            # features for the wider search
python -m sepsis_models.explore base personal personal_site xgboost catboost gru
python -m sepsis_models.run --model gru_label lstm_label --features engineered raw --tag pooled --seed 0   # also seeds 1 and 2, and --max-hours 48
python -m sepsis_models.sequence                            # LSTM against GRU; needs those runs and LightGBM reg2, seeds 0 to 2
python -m sepsis_models.alarm_rules personal_site
python -m sepsis_models.tune 48
python -m sepsis_models.combine bag tuned                   # also base, personal_site, xgboost, catboost
python -m sepsis_models.combine confirm
uv run --with jupyterlab jupyter lab notebooks
```

The networks train on the CPU, but PyTorch still reserves a little GPU memory if it finds a GPU. On a shared machine, set `CUDA_VISIBLE_DEVICES` to an empty string first.

Regularised LightGBM runs (`reg2`) add this (Windows PowerShell quoting):

```
--tag reg2 --params '{\"num_leaves\":8,\"min_data_in_leaf\":2000,\"lambda_l2\":100,\"feature_fraction\":0.3}'
```

Each run writes `results/runs/<run>.json` with its settings, seed, data hash and git commit, and `results/predictions/<run>.parquet` with a score for every validation and test hour. All finalist and cross-hospital runs reported here come from commit `40df587`, and the 48-hour runs from `9a0f6da` and `c6d599a`. Earlier exploratory runs, such as the unregularised LightGBM and the first GRU versions, have an empty commit field.

## Sources

- Reyna et al. (2020), *Early Prediction of Sepsis From Clinical Data: The PhysioNet/Computing in Cardiology Challenge 2019*. [PubMed](https://pubmed.ncbi.nlm.nih.gov/31939789/)
- Wolfrath et al. (2024), *Stronger Baseline Models*. Reports the winner's cross-validated AUROC of 0.868 and negative utility for all top-five teams at the third hospital. [arXiv:2409.12116](https://arxiv.org/abs/2409.12116)
- *A methodological systematic review of validation and performance of sepsis real-time prediction models*, npj Digital Medicine (2025). Median utility falls from 0.381 in internal to −0.164 in external validation. [Record](https://doaj.org/article/15a56ad099d34d879357b0dc70dd0823)
