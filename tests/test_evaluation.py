import numpy as np
import pandas as pd
import pytest
from lifelines import CoxPHFitter, KaplanMeierFitter

from novartis.evaluation import (
    auc_at,
    bootstrap_scores,
    breslow_survival,
    brier,
    calibration_table,
    compare,
    kaplan_meier_at,
)
from novartis.explain import exact_shapley
from novartis.metric import cindex
from novartis.models import censoring_survival


@pytest.fixture
def data():
    rng = np.random.default_rng(3)
    x = rng.normal(size=400)
    progress, lost = rng.exponential(np.exp(-x) * 500), rng.exponential(900, 400)
    return x, np.ceil(np.minimum(progress, lost)), (progress <= lost).astype(int)


def test_bootstrap_row_zero_is_the_plain_cindex(data):
    x, time, event = data
    index = pd.MultiIndex.from_tuples([("a", i) for i in range(200)] + [("b", i) for i in range(200, 400)])
    predictions = pd.DataFrame({"good": x, "noise": np.random.default_rng(0).normal(size=400)}, index=index)
    scores = bootstrap_scores(predictions, time, event, draws=200)
    expected = np.mean([cindex(time[s], event[s], x[s]) for s in (slice(0, 200), slice(200, 400))])
    assert scores.loc[0, "good"] == pytest.approx(expected)
    result = compare(scores, "noise").loc["good"]
    assert result["low"] > 0 and result["p_better"] == 1


def test_kaplan_meier_matches_lifelines(data):
    _, time, event = data
    curve = KaplanMeierFitter().fit(time, event)
    for horizon in (100, 365, 700):
        assert kaplan_meier_at(time, event, horizon) == pytest.approx(curve.predict(horizon))


def test_breslow_survival_matches_lifelines(data):
    x, time, event = data
    time = time + np.random.default_rng(1).uniform(0, 0.5, 400)  # no ties, where the two methods agree
    fitted = CoxPHFitter().fit(pd.DataFrame({"x": x, "t": time, "e": event}), "t", "e")
    beta = fitted.params_["x"]
    ours = breslow_survival(beta * x, time, event, beta * x[:5], [200, 600])
    theirs = fitted.predict_survival_function(pd.DataFrame({"x": x[:5]}), times=[200, 600]).T
    np.testing.assert_allclose(ours, theirs, atol=0.01)


def test_scores_match_scikit_survival(data):
    metrics = pytest.importorskip("sksurv.metrics")
    from sksurv.util import Surv

    x, time, event = data
    y, censoring = Surv.from_arrays(event == 1, time), censoring_survival(time, event)
    survival = np.exp(-0.002 * 365 * np.exp(x))
    _, expected = metrics.brier_score(y, y, survival[:, None], [365])
    assert brier(time, event, survival, 365, censoring) == pytest.approx(expected[0], abs=0.003)
    expected_auc, _ = metrics.cumulative_dynamic_auc(y, y, x, [365])
    assert auc_at(time, event, x, 365, censoring) == pytest.approx(expected_auc[0], abs=0.003)


def test_same_day_progression_leaves_before_censoring():
    # Day 1: one patient progresses, one is lost. The first cannot be lost any more, so the risk is 1 in 3, not 1 in 4.
    curve = censoring_survival([1, 1, 2, 3], [1, 0, 1, 1])
    assert curve(2) == pytest.approx(2 / 3)


def test_intervals_for_many_comparisons_are_wider(data):
    x, time, event = data
    rng = np.random.default_rng(0)
    index = pd.MultiIndex.from_product([["a"], range(400)])
    table = pd.DataFrame({f"m{i}": x + rng.normal(size=400) for i in range(8)}, index=index)
    result = compare(bootstrap_scores(table, time, event, draws=300), "m0").drop(index="m0")
    assert (result["all_high"] - result["all_low"] > result["high"] - result["low"]).all()


def test_calibration_table_spots_probabilities_that_are_too_high():
    rng = np.random.default_rng(0)
    rate = rng.uniform(0.0005, 0.004, 6000)
    time, truth = rng.exponential(1 / rate), np.exp(-365 * rate)
    good = calibration_table(time, np.ones(6000), truth, 365)
    assert good["predicted"].is_monotonic_increasing  # group 1 has the highest risk
    np.testing.assert_allclose(good["predicted"], good["observed"], atol=0.05)
    too_high = calibration_table(time, np.ones(6000), truth + 0.2, 365)
    assert (too_high["predicted"] - too_high["observed"]).min() > 0.1


def test_exact_shapley_shares_an_interaction_equally():
    known = (np.arange(8)[:, None] >> np.arange(3)) & 1
    values = 2 * known[:, 0] + 3 * known[:, 0] * known[:, 1]  # player 2 does nothing
    np.testing.assert_allclose(exact_shapley(values), [3.5, 1.5, 0], atol=1e-12)
    assert exact_shapley(np.stack([values, values], axis=1)).shape == (3, 2)
