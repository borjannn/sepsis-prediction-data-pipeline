---
title: "What looks like early warning"
subtitle: "An interpretable hazard model for sepsis, and five ways the PhysioNet 2019 data can mislead"
author:
  - Borjan Dimeski
  - Andrej
  - Martin
date: December 2026
lang: en-GB
papersize: a4
fontsize: 10.5pt
margin: {x: 2.3cm, y: 2.3cm}
---

## Summary {.unnumbered}

We studied early warning of sepsis with the public data of the PhysioNet/CinC Challenge 2019: hourly intensive care records of 40,336 patients from two hospitals. We did not try to beat the challenge scores. We built a simple model we can explain completely, a discrete-time hazard model, tested it on simulated data with known answers, and then used it to show how results on this dataset can mislead.

The main finding concerns time in the ICU. In the public data, records of patients without sepsis almost never go past hour 60, while records of septic patients do. A rule that raises an alarm for everyone from hour 54 on, without looking at the patient, reaches a normalised challenge utility of 0.281 on our test patients. Our logistic model reaches 0.343, and boosted trees with 262 features reach 0.349. From hour 60 on, the rule and every model that sees ICU time earn practically the same 0.256.

Four more experiments change one thing at a time:

- Letting future measurements into a "6-hour risk" raises the AUROC by 0.014 to 0.022.
- Splitting rows instead of patients raises it from 0.756 to 0.970 for flexible trees, and by only 0.006 for logistic regression.
- Features that describe *when* something was measured did not measurably improve the ranking of test patients, and some of their coefficients change sign between the hospitals.
- The logistic model predicts the right number of events overall, but is off by about 20% within each hospital, in opposite directions.

# The problem and how it is scored

Sepsis is a life-threatening organ dysfunction caused by the body's response to infection [@sepsis3]. Treatment is urgent, so a system that warns early would be useful. The PhysioNet/CinC Challenge 2019 [@reyna] asked for exactly that: at every hour of an ICU stay, decide whether to raise an alarm, using only what is known so far.

**The label.** Each patient-hour carries a `SepsisLabel`. For septic patients it turns to 1 six hours *before* clinical onset and stays 1 until the record ends. We call the first positive hour *T*. Clinical onset is therefore *T* + 6.

**The score.** The official utility rewards an alarm between 12 hours before and 3 hours after clinical onset, most of all 6 hours before (+1). A missed case costs up to 2 points, and every false alarm hour costs 0.05. The total is scaled so that 0 means "never alarm" and 1 means the best possible alarms. The best official score on the hidden test data was 0.360.

**Our question.** We ask how much of the measured performance describes the patient, and how much describes the way the data were collected, split and scored.

# What earlier teams decided

We read the challenge papers by decision and not by rank. The full table is in `docs/mining/LITERATURE.md`. Three points shaped our work.

**The best scores are too close to rank.** The leading entries lie between 0.337 and 0.364, and we found no intervals for them in the papers. All of them use gradient-boosted trees, and most describe the timing of measurements in some way [@morrill; @du; @zabihi; @singh; @yang].

**Good at home, worse than silence elsewhere.** At a third hospital that nobody had seen, the four leading entries for which we found this score got −0.042, −0.146, −0.094 and −0.048 [@du; @zabihi; @singh; @yang]. A negative score means that never raising an alarm would have been better. A review of 91 sepsis models reports the same pattern: the median utility falls from 0.381 in internal to −0.164 in external validation [@wang].

**Time alone goes a long way.** The winners report a cross-validated utility of 0.282 for a model that sees nothing but time, against 0.430 for their full model [@morrill]. Singh et al. noticed that almost all patients without sepsis stay under 60 hours [@singh]. We did not find a paper that connects the two observations or measures the consequence. Our search was not systematic, so we do not claim to be first.

Two terms are easy to confuse. *Path signatures*, the winning idea, summarise how several curves moved over a window and in which order. *Bayesian optimization* [@yang] is a way of tuning settings; it is not a Bayesian model like the one in Section 8.

# Data and preparation

## From raw files to an analysis table

Our data warehouse loads all files, checks them and produces one row per patient-hour: 1,552,210 rows. Patients were split once, 70/15/15, stratified by hospital and outcome. All means, medians and clipping limits come from training patients only. Every feature uses the current and earlier hours only, and an automated test checks this by cutting records short and recomputing.

::: {.table-from name="hospitals"}
Table: Training patients of the two hospitals. {#tbl-hospitals}
:::

The hospitals differ in more than the share of septic patients. In hospital A, 36.5% of records start after the first ICU hour, against 6.4% in B. Lactate is measured in 3.4% of hours in A and 1.9% in B.

## Two targets

A model needs a precise question. We use two and never mix their numbers.

| | Window target | Hazard target |
|:-----|:--------|:--------|
| Question at hour *t* | Will the label turn positive in the next 6 hours? | Does it turn positive in *this* hour, given that it has not yet? |
| Rows used | Hours before *T* | Hours after the first record, up to and including *T* |
| Training rows | 907,255 | 1,038,175 |
| Positive rows | 9,780 (1.08%) | 1,745, one per patient |

: The two prediction targets. {#tbl-targets}

Hours after *T* are left out: the question no longer makes sense there. For patients without sepsis, the last 6 hours are left out of the window target, because their window is not fully observed. Patients already positive in their first record cannot be warned and are left out of training.

## Features

We fixed 23 clinical features before fitting anything: age, sex, time in hospital before the ICU, vital signs, their 6-hour changes, temperature extremes, and nine laboratory values. Missing values are carried forward for a limited time that depends on the variable, then replaced by the training median. A second set adds 14 *missingness features*, such as "hours since lactate was measured" and "lactate never measured yet".

## The data stop at hour 60

![Left: records of patients without sepsis stop at hour 60. Middle: the event rate therefore jumps. Right: treating the end of a record as ordinary censoring gives an absurd risk of sepsis. Training patients.](artefact.png){#fig-artefact}

Figure @fig-artefact shows the most important fact about this dataset. Among training patients without sepsis, 397 records end at hour 59 and only 4 at hour 60. Records of septic patients have no such limit. As a result, the hourly event rate in hospital A rises from 1.0 per 1,000 hours at 25–48 h to 15.5 from hour 60 on. **Of all training events, 37% (641 of 1,745) happen at hour 60 or later.**

A patient who is still in the data at hour 65 is almost certainly a future sepsis case. That follows from how the records were selected and says nothing about physiology.

**Were long stays cut short or left out?** We simulated both. If long non-septic stays had been *cut* at hour 60, 9,357 simulated records would end at hour 59, and the event rate would stay flat until then. If they had been *left out*, there would be no pile-up, and the rate would already rise between hours 49 and 59, from 2.9 to 7.8 per 1,000 in the simulation. The real data look like the second case. We cannot prove it from the data alone.

**Consequences.** Ending a record is not independent of the outcome, so methods that assume it is give nonsense. One minus the Kaplan–Meier curve puts the risk of sepsis in hospital A at 82% after a week. The cumulative incidence, which treats leaving the ICU as a competing event, gives 7.5%. If long stays are missing altogether, they are also missing from the early hours, so even early risks are somewhat too high. We can describe this but not repair it.

# The hazard model

## Definition and likelihood

Let $T_i$ be the hour in which the label of patient $i$ turns positive. The discrete-time hazard is the probability that it happens now, given that it has not happened yet:

$$h_i(t) = P(T_i = t \mid T_i \ge t, x_{it}).$$

We model it on the logit scale, with one baseline level for each group of ICU hours $g(t)$ (0–6, 7–12, 13–24, 25–48, 49–59 and 60+) and the features $x_{it}$:

$$\log\frac{h_i(t)}{1-h_i(t)} = \alpha_{g(t)} + x_{it}^\top \beta.$$

A patient with an event at hour $T_i$ survived every earlier hour and then had the event. A patient without an event survived every hour. With $y_{it} = 1$ only in the hour of the event, the log-likelihood is

$$\ell(\alpha,\beta) = \sum_i \sum_{t \in R_i} \bigl[\, y_{it} \log h_i(t) + (1-y_{it}) \log\bigl(1-h_i(t)\bigr) \,\bigr],$$

where $R_i$ are the hours in which patient $i$ was at risk. This is exactly the likelihood of a logistic regression on patient-hours [@allison; @singer]. The rows of a patient are not independent, but the *product of conditional probabilities* is still correct, because a patient has at most one event.

We wrote our own Newton–Raphson fit so that every step can be explained. It agrees with `statsmodels` to at least six decimals. Replacing the logit with the complementary log-log link gives the grouped proportional hazards model [@prentice], the discrete relative of the organisers' Weibull–Cox reference model. In our data the two links give practically the same predictions, because hourly hazards are tiny.

## From an hourly hazard to a 6-hour risk

If the hazards of the next 6 hours were known, the risk of an event in that window would be

$$\pi_i(t) = 1 - \prod_{k=1}^{6} \bigl(1 - h_i(t+k)\bigr).$$

But $h_i(t+k)$ depends on measurements from hour $t+k$, which nobody has at hour $t$. We therefore keep the patient's features at their current values and move only the ICU clock forward. We call this the *frozen* risk. Section 6.1 shows what happens without this step.

## What the coefficients say

![Odds ratios of the hazard model with 95% intervals clustered by patient. Above the line: clinical values. Below: missingness features.](coefficients.png){#fig-coefficients width=78%}

Higher heart rate, faster breathing, fever, a high white cell count, more oxygen support and lower blood pressure go with a higher hazard (Figure @fig-coefficients). In the first 48 hours, one standard deviation more in respiratory rate multiplies the odds by 1.23 (1.15 to 1.32). These directions make clinical sense, and they hold in both time windows.

Three cautions apply.

- **Coefficients describe associations.** Treatment changes the values, and sicker patients are watched more closely. Nothing here shows a cause.
- **Changes are read next to levels.** A rise in breathing rate over 6 hours has an odds ratio *below* 1. With the current value held fixed, a bigger rise means a lower value before. It does not mean that rising is good.
- **The strongest effects are not physiology.** "Lactate never measured yet" has an odds ratio of 0.53 over all hours, further from 1 than any clinical value (it compares yes with no, the others one standard deviation). It probably reflects that nobody saw a reason to order the test.

**Standard errors.** In the hazard model, clustering by patient changes the standard errors by only 2–5%. In the window model, one future event makes up to six neighbouring rows positive, and ordinary standard errors are too small by a factor of 2.2 to 2.4.

## Before the label turns positive

![Average values before the first positive label, compared with patients without sepsis at the same ICU hour and hospital. Bands: 95% intervals. Training patients.](trajectories.png){#fig-trajectories}

Septic patients differ long before the label (Figure @fig-trajectories). Their heart rate is already 3.9 beats per minute higher 24 hours earlier, and the gap grows only slowly. There is no sharp change that a model could catch. This limits what any early-warning model can do with hourly data.

## What the model leaves out

The hour is an arbitrary unit. Death and discharge are competing events that the data do not separate. Leaving the ICU depends on health, and above all on the selection at hour 60. Patients differ in ways we do not measure. Section 5 shows how much some of these matter.

# Rehearsal on synthetic data

Before fitting real data, we simulated 4,000 patients per repetition from a hazard model with known coefficients and ran the same code on them.

::: {.table-from name="recovery"}
Table: Coefficient recovery over 1,000 simulated datasets. Coverage is the share of 95% intervals that contain the truth. {#tbl-recovery}
:::

The code recovers what we put in (Table @tbl-recovery). A feature with no effect was called significant in 5.7% of datasets, close to the intended 5%.

Then we broke things on purpose:

::: {.table-from name="breakage"}
Table: Error in the coefficient of the first simulated feature after one deliberate mistake or difficulty. {#tbl-breakage}
:::

Two lessons matter for the real analysis. Rows after the event must be removed. And when a value is measured in only 15% of the hours and carried forward, its coefficient shrinks by a third. **Small coefficients of laboratory values in our models may partly reflect how rarely they are measured.**

This rehearsal checks our code and logic. It says nothing about medicine, and it cannot reveal a problem we did not think of simulating.

# Five ways to mislead yourself

Each experiment changes one thing and keeps everything else fixed. Results are for test patients unless stated otherwise.

## Future values inside a "6-hour risk"

The formula for $\pi_i(t)$ invites a mistake: insert the hazards of the next six rows, which are already in the table. The result is called a 6-hour risk, but it uses measurements from the future.

![The same fitted hazard model, scored with real future values (leaky) and with current values only (frozen), next to the logistic model. Test patients.](test_leakage.png){#fig-leakage}

With values and missingness features, the leaky version raises the AUROC from 0.775 to 0.798 (+0.022, interval 0.016 to 0.029). Among patients at the same ICU hour the gain is 0.051 (0.037 to 0.066). Without missingness features it is smaller, 0.014 and 0.037. Knowing *that* a test will be ordered in three hours is information too. The honest version performs like the logistic model trained directly on the window target (0.775 and 0.779).

The gain looks modest, and that is what makes it dangerous: nobody would become suspicious of 0.798.

## Splitting rows instead of patients

We trained the same models twice and scored them on *identical* rows. In one version, the training data also contained other hours of the same patients.

![The same evaluation rows, with and without other hours of the same patients in the training data. Validation patients.](validation_row_split.png){#fig-split}

Logistic regression hardly benefits (+0.006 AUROC for the 6-hour target). Flexible trees go from 0.756 to 0.970, and their AUPRC from 0.044 to 0.656. A regression with 43 coefficients cannot memorise patients, but a flexible model can. If we had tested only our own simple model, we would have concluded that row splitting is harmless.

This may explain some published results. One paper reports an AUROC of 0.96 on the same data, and its text describes balancing the rows and splitting them with a function that splits by row unless told otherwise [@khoushabar]. We repeated those steps with a random forest: 0.966 with a row split and 0.793 with a patient split. Using only age, hours before ICU admission and ICU hour, the row split still gives 0.904, because these three numbers almost identify the patient. We worked from the text of the paper and did not run its code. We show a sufficient explanation, not a proof.

## The missingness paradox

Septic patients are tested more often. In the 12 hours before the label, lactate is measured in 5.9% of hours, against 2.5% for patients without sepsis at the same ICU hour. So missingness should help. But it describes what doctors do, and doctors differ between hospitals.

![Change in performance when missingness features are added, for all combinations of training and test hospital. Test patients.](test_missingness.png){#fig-missingness}

We expected a gain within a hospital and a loss across hospitals. On test patients, no logistic model gains or loses clearly (Figure @fig-missingness). The only combination whose interval excludes zero is a small loss for trees trained in B and used in A (−0.014, −0.028 to −0.000). For the model trained on both hospitals the AUROC changes by 0.005 (−0.006 to 0.015). Its utility does rise, by 0.021 (0.002 to 0.037), a borderline result among many comparisons.

**This is a case where the validation data had told a better story.** There, the gain within hospital A was 0.020 (0.004 to 0.037). On test patients it is 0.006 (−0.008 to 0.020). We report the test result.

The coefficients give a clearer answer than the scores. "Lactate never measured yet" lowers the log-odds by 1.07 in hospital A and *raises* it by 0.47 in B. For pH the direction is reversed: +0.30 in A and −1.60 in B. The same gap in the record means different things in different hospitals.

What does transfer badly is the model as a whole. Tested in B, logistic regression trained in A reaches an AUROC of 0.728, against 0.775 when it is trained in B itself (values only).

## The ICU clock

![Left: AUROC over all pairs of patient-hours, and over pairs at the same ICU hour. Right: where each model earns its challenge utility. Test patients.](test_time_artefact.png){#fig-time}

A model that knows only the ICU hour reaches an AUROC of 0.717. A model with 37 features of the patient but no clock also reaches 0.717. To separate the two, we compare only patients at the *same* ICU hour. The clock then falls to exactly 0.5, and our logistic model from 0.779 to 0.663.

The utility is affected even more. We split it by the period in which it is earned (Figure @fig-time, right). From hour 60 on, "alarm for everyone" earns 0.256, and so does every model with a clock. **In the first 48 hours, where a warning would be real work, our logistic model earns 0.057 and boosted trees with the same features 0.061.** The rule earns 82% of the logistic model's total utility.

The models do know something beyond the clock: the logistic model beats the rule by 0.063 (0.035 to 0.088). But a utility near 0.34 on data like these mostly says that the model can tell time.

## Good ranking, but what alarms?

Overall, the logistic model predicts the right number of events: observed over expected is 1.03 (0.92 to 1.13). Inside each hospital it does not (Figure @fig-calibration). In A, 21% more events happen than predicted; in B, 19% fewer. The two errors cancel. The spread of risks is also wrong by period: the calibration slope is 1.46 at hours 13–24, where risks are not spread enough, and 0.52 from hour 60, where they are spread too much.

![Calibration of the logistic model by hospital, and observed over expected events by period and hospital. Test patients.](test_calibration.png){#fig-calibration}

Alarm timing shows what the clock hides. At onset, the logistic model has warned about 56% of all septic patients. For labels after hour 48 the figure is 99%, and simply waiting achieves 100%. For labels up to hour 48 it is **26%**, against 36% for the trees and 12% for the rule (Figure @fig-lead).

![Share of septic patients who already had an alarm, by hours before clinical onset, for three models that alarm about 20% of patients without sepsis. The grey band is the period rewarded by the challenge. Test patients.](test_lead_time.png){#fig-lead}

# Final evaluation

We chose thresholds, alarm policies and all experiment designs on validation patients, committed them, and scored the test patients once: 6,048 patients, of whom 386 could be warned (Table @tbl-models).

- **The hazard and the logistic model perform alike.** The difference in AUROC is −0.004 (−0.010 to 0.003).
- **Boosted trees rank better.** With the same features the gain is 0.020 (0.007 to 0.033), and with all 262 features it is 0.041 (0.028 to 0.056). In utility we cannot tell them apart from the logistic model: +0.006 in both cases, with intervals from about −0.02 to 0.03.
- **Results carried over from validation.** The logistic model had a validation utility of 0.320 and gets 0.343 on test patients.

::: {.table-from name="models"}
Table: Results on test patients. AUROC, same-hour AUROC and AUPRC refer to the 6-hour target (event rate 1.1%). Brackets: 95% intervals from 1,000 resamples of patients. {#tbl-models}
:::

::: {.table-from name="alarms"}
Table: What the alarms look like at the threshold with the best validation utility. "Too early" means more than 12 hours before clinical onset. {#tbl-alarms}
:::

The threshold with the best utility is not a comfortable one. The logistic model alarms 35% of all patients without sepsis at some point, and most first alarms for septic patients come more than 12 hours before onset, when the challenge gives no reward for them. A single number does not show this.

**What each metric shows and hides**

| Metric | Shows | Hides |
|:-----|:--------|:----------|
| AUROC | How well patient-hours are ranked | That ICU time alone reaches 0.72; how rare events are |
| Same-hour AUROC | Ranking among comparable patients | Whether the risk level is right |
| AUPRC | How many flagged hours are real | Depends on the event rate, so it cannot be compared between datasets |
| Brier score, scaled | Overall error of the probabilities | At 1% events even good models score near 0 (ours: 0.02) |
| Calibration | Whether 2% means 2% | Errors that cancel between groups |
| Utility | Value under one set of rewards | When and for whom it is earned |
| Alarm timing and burden | What a ward would experience | Whether anyone acts on the alarm |

: What each metric shows and hides. {#tbl-metrics}

# A Bayesian version

A Bayesian model gives a distribution for each coefficient and each risk instead of one number. We fitted the same likelihood with priors $\beta_j \sim N(0, 1)$ to a subset the sampler can handle: 172 events in 168,095 patient-hours of the first 48 hours, with 8 features.

**It worked technically.** The four chains agree (largest $\hat R$ 1.004, no divergences), prior and posterior predictive checks look reasonable, and halving or more than doubling the prior width changes nothing that matters.

**It agreed with maximum likelihood.** For heart rate, the posterior mean is 0.167 with standard deviation 0.080; maximum likelihood gives 0.169 with standard error 0.079. Validation AUROC is 0.671 for both.

**What it adds is a statement about certainty.** For a typical patient-hour, the upper end of the 95% interval of the risk is 2.4 times the lower end. We also tried an alarm that needs the risk to be high *with 80% certainty*. At the same burden of 20% it warned 41% of septic patients, against 42% for the posterior mean. So it did not help here.

This uncertainty covers the coefficients only. The model does not know that its data stop at hour 60. No interval in this section, however wide, would have warned us about that.

# Discussion

**What we learned.** A simple model we understood fully was more useful than a stronger one, because we could ask it questions. The most important result came from counting where records end, before any modelling.

**What we expected and got wrong.** We wrote our expectations down before looking at results (plan, Section 5). We expected missingness features to help within a hospital, and could not confirm it for the ranking. We expected a small gap between the logistic model and boosted trees with the same features. Overall it is small (0.020), but at the same ICU hour it is 0.048, which is not. We expected uncertainty to be useful for alarms, and it was not.

**What we would tell the next student**

1. Before modelling, plot when records end, separately for both outcomes.
2. Compare every model with a rule that knows only the clock.
3. Split by patient, and test the split with a model that *can* memorise.
4. Whenever a risk refers to the future, check which rows its inputs come from.
5. Look at results by hospital and by period. Errors cancel in totals.

**Limitations**

- We have two hospitals and no third one. The most important failure in this field, at a new hospital, is something we could only approach by training on one and testing on the other.
- We believe long stays were left out, but the organisers would have to confirm it.
- Laboratory values are placed in the hour given by the dataset. We do not know when a result was actually available.
- The label depends on what clinicians ordered. A model may learn their suspicion instead of the disease.
- With 386 test events, differences below about 0.02 in AUROC or 0.03 in utility are hard to detect. Our intervals treat the models as fixed.
- Two experiments (row splitting and the published recipe) and the Bayesian model were evaluated on validation patients.
- We compared several models, metrics and subgroups without correcting for it. Single borderline intervals should not carry a conclusion.

**We do not claim** a state-of-the-art model, clinical usefulness, or that one family of models is better than another.

# Reproducibility and use of AI {.unnumbered}

Code, configuration, tables, figures and executed notebooks are in the repository. Every run stores its commit, configuration, data version and random seed. `make all` repeats everything except the test run. The tables in this paper are generated from `reports/tables`, and `paper/check_numbers.py` compares the numbers in the text with the same files.

This project was made with substantial help from an AI assistant (Claude, by Anthropic, used through Claude Code). It wrote the plan, most of the code, the analyses and the first complete draft of this paper and the slides, following the course guide and our instructions. Facts from the literature were taken from the papers and not from the assistant's memory, except where the notes say a source could not be opened. The authors are responsible for checking the code, the results and the text.

# References {.unnumbered}
