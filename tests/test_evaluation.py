import numpy as np
import pandas as pd
import pytest
from lifelines import CoxPHFitter, KaplanMeierFitter

from novartis.evaluation import auc_at, bootstrap_scores, breslow_survival, brier, compare, kaplan_meier_at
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
