# %% [markdown]
# # 2. Rehearsal on synthetic data
#
# Tasks M2 and M3. We generate patients whose true risk we know, then run our **real** code on them. If it cannot recover the truth here, it cannot be trusted on real data.
#
# The full study (1,000 repetitions) is `make simulate`. Below we look at one simulated cohort, then at the saved results.

# %%
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from sepsis_mining.models import fit_linear
from sepsis_mining.show import table
from sepsis_mining.simulate import SIM_FEATURES, SimParams, simulate_cohort

# %matplotlib inline

# %% [markdown]
# ## One cohort by hand
#
# The hourly risk is
#
# $$\text{logit}\, h(t) = a_{\text{period}} + 0.8\,X_1(t) + 0.5\,X_2(t) + 0.03\,(\text{age} - 62)$$

# %%
params = SimParams()
cohort = simulate_cohort(params, np.random.default_rng(1))
model = fit_linear(cohort, target="hazard", features=SIM_FEATURES, clip=None)
scale = model.prep.scales()
pl.DataFrame({
    "term": model.prep.names, "truth": [params.b1, params.b2, params.b_age],
    "estimate": model.beta / scale, "standard_error": model.fit.se[model.n_baseline:] / scale,
})

# %% [markdown]
# ## The acceptance gate
#
# Scenario `correct`, 1,000 repetitions. The limits were fixed in the plan before the run: bias below 5%, coverage of the 95% interval between 92% and 98%, standard errors within 10%.

# %%
recovery = table("simulation_recovery")
recovery.filter(pl.col("scenario") == "correct").select(
    "term", "truth", "mean_estimate", "bias_pct", "coverage", "se_ratio"
)

# %% [markdown]
# ## What breaks it
#
# Each scenario makes one deliberate mistake, or adds one difficulty.

# %%
names = {
    "correct": "Correct model", "real_event_rate": "Correct, rare events",
    "clipped": "Extreme values clipped", "after_event_as_0": "Rows after the event left in, as 0",
    "after_event_as_1": "Rows after the event left in, as 1",
    "shifted_ahead": "Predictors taken one hour ahead",
    "sparse_measurements": "Values measured in 15% of hours",
    "hidden_differences": "Hidden differences between patients",
}
d = recovery.filter(pl.col("term") == "x1")
fig, ax = plt.subplots(figsize=(8, 3.6))
for i, (key, label) in enumerate(names.items()):
    r = d.filter(pl.col("scenario") == key).row(0, named=True)
    half = 1.96 * r["empirical_sd"]
    ax.hlines(-i, r["mean_estimate"] - half, r["mean_estimate"] + half, color="#257de0", lw=2)
    ax.plot(r["mean_estimate"], -i, "o", color="#257de0")
ax.axvline(0.8, color="#666666", ls="--", lw=1.2)
ax.set_yticks([-i for i in range(len(names))], names.values())
ax.set(title="Estimated effect of X1 (truth 0.8), spread over repetitions", xlabel="Coefficient")
plt.show()

# %% [markdown]
# - Rows after the event must go: with the usual `SepsisLabel` as target the effect shrinks by about a third.
# - Taking a predictor from one hour ahead does *not* make the coefficient larger, it makes it wrong. For prediction, though, it helps: see the next table.
# - Values that are measured rarely and carried forward lose about a third of their effect. Our real laboratory coefficients are therefore probably too small.

# %%
table("simulation_future_shift")

# %% [markdown]
# ## Where does the jump at hour 60 come from?
#
# We simulate a constant risk and then treat long non-septic stays in two ways. In the real data the event rate already rises between hours 49 and 59, and records do **not** pile up at hour 59.
#
# Only *dropping* long non-septic stays gives both. It also raises the rate in earlier hours: the real data probably overstate the risk everywhere.

# %%
table("simulation_long_stays").pivot("mechanism", index="icu_hours", values="events_per_1000")

# %%
table("simulation_record_ends").filter(pl.col("last_hour").is_between(56, 62)).pivot(
    "mechanism", index="last_hour", values="patients"
)

# %% [markdown]
# ## The whole pipeline
#
# Both models are compared with the **true** 6-hour risk. Freezing the patient's values for 6 hours costs little ranking quality, but makes risks too extreme: the calibration slope is below 1. In the real data this matters less, because values change more slowly than in this simulation or are carried forward anyway.

# %%
table("simulation_pipeline").select(
    "risk", "auroc", "mean_abs_error_vs_truth", "correlation_with_truth", "calibration_slope"
)

# %% [markdown]
# ## What this does not show
#
# The simulation proves that the code does what the formulas say. It does not prove that real risk is linear, that the right variables are in the model, or that patients leave the ICU for reasons unrelated to sepsis.
