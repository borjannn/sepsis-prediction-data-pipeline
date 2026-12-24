# %% [markdown]
# # 1. Getting to know the data
#
# Task B2. Only the first table uses all patients (it counts patients, hours and labels). Everything else uses **training patients**.
#
# The numbers come from `sepsis_mining.studies.eda`. Run `make eda` to recompute them.

# %%
import polars as pl

from sepsis_mining.data import load_table
from sepsis_mining.show import figure, table
from sepsis_mining.targets import add_targets

df, version = load_table()
print(version, f"{df.height:,} patient-hours")

# %% [markdown]
# ## From hours to targets
#
# An invented patient whose label turns positive in hour 20. `T` is that hour. Clinical onset is `T + 6`, because the challenge moved the labels 6 hours ahead.
#
# - `in_risk`: can the event still happen in this hour? The hazard model uses these rows.
# - `y_hazard`: does it happen in this hour?
# - `y_window`: does it happen within the next 6 hours? The logistic model uses this, on rows with `in_window`.

# %%
hours = list(range(1, 30))
patient = pl.DataFrame({"patient_id": "invented", "hour": hours, "sepsis_label": [int(h >= 20) for h in hours]})
add_targets(patient).select("hour", "sepsis_label", "in_risk", "y_hazard", "in_window", "y_window").filter(
    pl.col("hour").is_between(12, 22) | (pl.col("hour") <= 2)
)

# %% [markdown]
# ## Patients, hours, labels

# %%
table("eda_counts")

# %% [markdown]
# ## The two hospitals
#
# Hospital A has more sepsis. Its records often start later than ICU hour 1, which matters for "never measured yet" features.

# %%
table("eda_hospitals")

# %% [markdown]
# ## The ICU-time artefact
#
# This is the most important finding of the exploration.
#
# - **Left:** records of non-septic patients stop at hour 60, almost all at once. Records of septic patients do not.
# - **Middle:** so the event rate jumps at hour 60. Whoever is still in the data is probably septic.
# - **Right:** treating the end of a record as ordinary censoring gives an absurd risk (over 80% after a week). Treating it as a competing event gives about 7%.
#
# There is a second, smaller oddity: few records end shortly before hour 36 and many right after. This also points to selection by length.

# %%
figure("artefact")
table("eda_event_rates").select("hospital", "icu_hours", "at_risk_hours", "events", "per_1000", "low", "high")

# %% [markdown]
# ## What gets measured
#
# Vital signs almost every hour, laboratory values rarely. The hospitals differ a lot, for example in FiO2, pH and end-tidal CO2.

# %%
figure("missingness")

# %% [markdown]
# Before the label turns positive, staff already measure more. The last two columns compare septic patients in the 12 hours before the label with non-septic patients at the *same* hour and hospital.

# %%
(
    table("eda_measurement")
    .with_columns(ratio=pl.col("septic_12h_before_label_pct") / pl.col("nonseptic_same_hour_pct"))
    .select("display_name", "hospital_A_pct", "hospital_B_pct", "septic_12h_before_label_pct",
            "nonseptic_same_hour_pct", "ratio")
    .sort("ratio", descending=True).head(12)
)

# %% [markdown]
# ## Do patients change before the label?
#
# Septic patients differ from others, but they mostly differ **already 24 hours before**. The gap grows only a little. That limits how well any model can say *when* sepsis starts.
#
# Reading help: the patients behind each point differ. Only patients whose label came late enough have a value at −24 hours, and hours after 59 are left out because nobody is left to compare with.

# %%
figure("trajectories")

# %% [markdown]
# ## What we take from this
#
# 1. Split the last baseline group at hour 60, and always compare with a model that knows only the time.
# 2. Report ranking among patients at the same ICU hour.
# 3. Test features about *measuring* across hospitals before trusting them.
