# %% [markdown]
# # 4. Five ways to fool yourself
#
# Tasks A6, M4, B6, B7. Each experiment changes **one** thing. Results are shown for test patients, except the row-split experiments, which only use training and validation patients.

# %%
import polars as pl

from sepsis_mining.show import figure, table

# %% [markdown]
# ## 1. Future values hidden in a "6-hour risk"
#
# A hazard model gives the risk for *this* hour. To get a 6-hour risk, one may multiply the hazards of the next 6 hours. But those hazards need the *measurements* of the next 6 hours, which nobody has yet.
#
# The honest version keeps the patient's current values. Both use the same fitted model.

# %%
figure("test_leakage")
table("test_leakage").filter(pl.col("risk") == "leaky - frozen")

# %% [markdown]
# ## 2. Splitting rows instead of patients
#
# Both arms are scored on exactly the same rows. In the "row split" arm, the *other* hours of the same patients were in the training data.

# %%
figure("validation_row_split")
table("validation_row_split").filter(pl.col("arm") == "inflation")

# %% [markdown]
# A regression with 43 coefficients cannot memorise patients. A flexible model can. So a harmless result with logistic regression would prove nothing.
#
# **A published recipe.** Balance the rows, split them at random, fit a random forest. This gives the kind of score found in some papers, and age, hours before ICU admission and ICU hour alone nearly get there: together they identify the patient.

# %%
table("validation_recipe").select("split", "evaluated_on", "positive_share", "auroc", "low", "high", "auprc", "accuracy")

# %% [markdown]
# ## 3. The missingness paradox
#
# How much do features about *when something was measured* add? Train on one hospital, test on both.

# %%
figure("test_missingness")

# %%
table("test_missingness").filter((pl.col("feature_set") == "gain from missingness") & (pl.col("model") == "logistic"))

# %% [markdown]
# ## 4. ICU time
#
# - **Left:** AUROC over all pairs of patients, against pairs at the same ICU hour. Time alone looks useful on the first and is worthless on the second.
# - **Right:** where the challenge utility is earned. From hour 60 on, "alarm for everyone" is as good as any model.

# %%
figure("test_time_artefact")

# %% [markdown]
# ## 5. Good ranking, but what alarms?
#
# Calibration of the logistic model, overall, by period and by hospital:

# %%
figure("test_calibration")

# %% [markdown]
# First alarms for three models that alarm about the same share of non-septic patients (20%, set on validation patients). The grey band is the period the challenge rewards. Split by when the label turned positive, the picture changes completely: patients with a late label are warned by the clock, patients with an early one mostly not at all.

# %%
figure("test_lead_time")
