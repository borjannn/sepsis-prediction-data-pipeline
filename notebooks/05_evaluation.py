# %% [markdown]
# # 5. Final evaluation on test patients
#
# Task E3. Scored once, with models, thresholds and policies fixed beforehand on training and validation patients (`configs/final.yaml`). Intervals come from resampling patients 1,000 times.

# %%
import polars as pl

from sepsis_mining.show import figure, table

models = table("test_models")

# %% [markdown]
# ## Ranking and calibration of the 6-hour target
#
# **AUROC** compares any two patient-hours. **Same-hour AUROC** compares only patients at the same ICU hour, so it cannot be earned by ICU time. **AUPRC** has to be read against the event rate of about 1%. **Slope** below 1 means risks are too extreme.
#
# Models marked "first 48 h" are scored on hours 1 to 42 only, so their row is not comparable with the others.

# %%
models.select("label", "auroc", "auroc_low", "auroc_high", "auroc_same_hour", "auroc_same_hour_low",
              "auroc_same_hour_high", "auprc", "brier_scaled", "calibration_slope", "observed_expected")

# %% [markdown]
# ## Challenge score
#
# 1 is the best possible, 0 means never alarming. The last three columns add up to the utility.

# %%
models.filter(pl.col("utility").is_not_null()).select(
    "label", "policy", "utility", "utility_low", "utility_high", "utility_to_48h", "utility_49_59h", "utility_from_60h"
)

# %% [markdown]
# ## Alarms
#
# Shares are of all septic patients who could be warned (label not already positive at the first record).

# %%
models.filter(pl.col("utility").is_not_null()).select(
    "label", "septic_too_early", "septic_in_reward_window", "septic_too_late", "septic_never",
    "median_lead_hours_to_onset", "nonseptic_ever_alarmed", "false_alarm_hours_per_patient_day"
)

# %% [markdown]
# ## At the same alarm burden
#
# The thresholds were set so that 20% of non-septic *validation* patients are alarmed at some point.

# %%
table("test_equal_burden").filter(pl.col("target_burden") == 0.2).select(
    "label", "nonseptic_ever_alarmed", "septic_alarm_before_onset", "septic_in_reward_window", "median_lead_hours_to_onset"
)

# %% [markdown]
# ## Differences between models
#
# Paired: both models are scored on the same resampled patients. An interval that contains 0 means we cannot tell them apart.

# %%
table("test_differences").filter(pl.col("metric").is_in(["auroc_same_hour", "utility"]))

# %% [markdown]
# ## Validation against test
#
# Thresholds were tuned on validation patients. If we had fooled ourselves, test utility would be clearly lower.

# %%
(
    table("validation_models").select("model", "label", validation_utility="utility", validation_auroc="auroc")
    .join(models.select("model", test_utility="utility", test_auroc="auroc"), on="model")
    .drop("model").filter(pl.col("validation_utility").is_not_null())
)

# %%
figure("test_time_artefact")
