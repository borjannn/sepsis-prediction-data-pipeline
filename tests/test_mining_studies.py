"""The studies' own logic: test-set lock, policy choice, acceptance gate, trees (PLAN.md §9)."""

import numpy as np
import polars as pl
import pytest

pytest.importorskip("lightgbm")

from sepsis_mining.evaluate import Bootstrap  # noqa: E402
from sepsis_mining.simulate import SimParams, simulate_cohort  # noqa: E402
from sepsis_mining.studies import evaluation, final  # noqa: E402
from sepsis_mining.studies.simulation import gate, one_repetition, recovery_table  # noqa: E402
from sepsis_mining.utility import utility  # noqa: E402


def test_test_split_is_locked_without_final_true(tmp_path):
    config = tmp_path / "final.yaml"
    for text in ("final: false\n", "final: 'yes'\n", "models: {}\n"):
        config.write_text(text)
        with pytest.raises(PermissionError):
            evaluation.final_test(str(config))
        with pytest.raises(PermissionError):
            final.experiments("test", str(config))


def test_choice_is_the_better_policy_and_reproducible():
    rows = simulate_cohort(SimParams(n=500, intercept=-6), np.random.default_rng(4))
    s = evaluation.Split(rows, Bootstrap.create(rows["patient_id"].to_numpy(), 2, 0))
    score = 1 / (1 + np.exp(-rows["x_1"].to_numpy()))
    choice = evaluation.choose(score, s)
    options = {p: choice[f"validation_utility_{p}"] for p in ("hourly", "latched")}
    assert options[choice["policy"]] == max(options.values())
    p = evaluation.policy_score(score, s["patient_id"], choice["policy"])
    again = utility(p >= choice["threshold"], s["u_pos"], s["u_neg"])
    assert again == pytest.approx(max(options.values()))


def test_gate_fails_on_a_wrong_risk_set():
    """The gate has to notice the mistake it was built for."""
    params = SimParams(n=1500)
    rows = []
    for seed in range(12):
        wrong = one_repetition("after_event_as_1", params, seed)
        rows += [r | {"scenario": "correct"} for r in wrong]
        rows += one_repetition("null_predictor", params, seed)
    assert not all(gate(recovery_table(pl.DataFrame(rows))).values())


def test_dropping_long_stays_raises_the_late_rate():
    rng = np.random.default_rng
    base = SimParams(n=8000, intercept=-7, baseline=(0.0,) * 6)
    rates = {}
    for kind in ("keep", "drop"):
        d = simulate_cohort(base.with_(long_stays=kind), rng(0)).filter("in_risk")
        d = d.filter(pl.col("hour").is_between(49, 59))
        rates[kind] = d["y_hazard"].mean()
    assert rates["drop"] > 2 * rates["keep"]
