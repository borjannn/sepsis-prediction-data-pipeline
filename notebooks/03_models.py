# %% [markdown]
# # 3. The models
#
# Tasks A1 to A5. Coefficients come from training patients, scores and curves from validation patients.
#
# ## The hazard model in five lines
#
# The hazard $h_{it}$ is the chance that patient $i$'s label turns positive in hour $t$, given it has not done so before:
#
# $$\text{logit}\, h_{it} = \alpha_{\text{period}(t)} + \beta^\top x_{it}$$
#
# A patient with an event at $T$ contributes $\prod_{t<T}(1-h_{it})\cdot h_{iT}$: no event in each earlier hour, then the event. A patient without one contributes $\prod_t (1-h_{it})$. That product is exactly the likelihood of a logistic regression with one row per hour at risk. This is why the risk set is the heart of the model.

# %%
import numpy as np
import polars as pl

from sepsis_mining.data import load_table
from sepsis_mining.hazard import fit_hazard, hazard
from sepsis_mining.show import figure, table
from sepsis_mining.targets import eligible, time_group

df, _ = load_table()
train = df.filter(pl.col("split") == "train")

# %% [markdown]
# The simplest case, ICU time only, can be checked by hand: the fitted hazard in each period equals events divided by hours at risk.

# %%
rows = train.filter(pl.Series(eligible(train, "hazard")))
X = np.eye(6)[time_group(rows["hour"].to_numpy())]
y = rows["y_hazard"].to_numpy().astype(float)
fit = fit_hazard(X, y, [f"period {k}" for k in range(6)], n_baseline=6)
pl.DataFrame({"fitted_per_1000": 1000 * hazard(fit.coef),
              "events / hours * 1000": 1000 * (X.T @ y) / X.sum(0)})

# %% [markdown]
# ## Coefficients
#
# Blue uses all hours, orange only the first 48, where the artefact is weaker. If a coefficient differs between the two, be careful with it.
#
# These are associations. "Lower blood pressure 6 hours ago" or "lactate never measured" are not causes.

# %%
figure("coefficients", 760)

# %%
coefficients = table("model_coefficients")
(
    coefficients.filter((pl.col("model") == "hazard_vm_48") & (pl.col("group") != "baseline"))
    .select("label", "ratio", "low", "high", "se", "se_clustered", "meaning")
)

# %% [markdown]
# **Standard errors.** For the hazard model, ordinary and patient-clustered errors nearly agree. For the window model they do not: up to six neighbouring rows describe the same event, so the ordinary errors are far too small.

# %%
(
    coefficients.filter(pl.col("group") != "baseline")
    .group_by("model", maintain_order=True)
    .agg((pl.col("se_clustered") / pl.col("se")).median().alias("clustered / ordinary (median)"),
         pl.col("events_per_coefficient").first())
)

# %%
figure("baseline_hazard", 560)

# %% [markdown]
# ## Six patients, drawn by a fixed seed
#
# Notice the steps at hours 49 and 60. They come from the calendar, not from the patient.

# %%
figure("cases")

# %% [markdown]
# ## Distribution of the risk scores
#
# Over all hours there is a second hump of high risks. In hours 1 to 42 it is gone: the hump was ICU time.

# %%
figure("risk_scores")

# %% [markdown]
# ## The same model in each hospital
#
# Clinical values mostly agree. Several missingness features change **direction**: "lactate never measured" goes with lower risk in A and not in B, "pH never measured" the other way round.

# %%
figure("hospital_coefficients")

# %% [markdown]
# ## Did our own choices matter?

# %%
table("model_sensitivity").select(
    "check", "auroc_main", "auroc_changed", "same_hour_auroc_main", "same_hour_auroc_changed",
    "largest_coefficient_change", "feature", "sign_changes_above_2_se"
)

# %% [markdown]
# ## Bayesian version
#
# 5,000 training patients, first 48 hours, 8 predictors. The posterior agrees with maximum likelihood on the same rows, and the prior scale hardly matters.

# %%
figure("bayes_coefficients", 720)

# %%
table("bayes_coefficients").filter(pl.col("prior_scale") == 1).select(
    "term", "posterior_mean", "low", "high", "mle", "rhat", "ess_bulk", "divergences"
)

# %% [markdown]
# Can the model reproduce the data it was fitted to? Observed events against the range simulated from the posterior:

# %%
table("bayes_posterior_predictive")

# %% [markdown]
# **Does uncertainty help the alarm?** "Alarm only if more than 80% of the draws exceed the threshold" is compared with the plain posterior mean, with the same share of non-septic patients alarmed.

# %%
table("bayes_alarms").select("score", "burden", "nonseptic_ever_alarmed", "septic_alarm_before_onset",
                             "septic_in_reward_window", "median_lead_hours_to_onset")
