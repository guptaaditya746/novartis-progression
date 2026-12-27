import numpy as np
import pandas as pd
import pytest
from lifelines import CoxPHFitter
from lifelines.utils import concordance_index

from novartis.data import DAY_COLUMNS, ID, validate
from novartis.features import baseline_last_change
from novartis.metric import cindex, competition_score
from novartis.models import PairwiseRidge, RidgeCox, cox_loss, martingale_residuals, pairwise_loss


@pytest.fixture
def survival():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(300, 3)), columns=list("abc"))
    time = np.ceil(rng.exponential(np.exp(-X["a"] + 0.5 * X["b"])) * 20)  # whole days, so times tie
    return X, time, rng.integers(0, 2, 300)


def test_cindex_matches_lifelines_with_ties(survival):
    X, time, event = survival
    risk = X["a"].round(1)
    assert cindex(time, event, risk) == pytest.approx(concordance_index(time, -risk, event))


def test_competition_score_ignores_shift_between_studies(survival):
    X, time, event = survival
    study = np.repeat([1, 2], 150)
    shifted = X["a"] + 100 * (study == 1)
    assert competition_score(time, event, X["a"], study) == pytest.approx(competition_score(time, event, shifted, study))


def test_cox_gradient_matches_finite_differences(survival):
    X, time, event = survival
    order = np.argsort(-time, kind="stable")
    args = (X.to_numpy()[order], time[order], event[order].astype(float), 0.1)
    beta, eps = np.array([0.3, -0.2, 0.1]), 1e-6
    numeric = [(cox_loss(beta + eps * d, *args)[0] - cox_loss(beta - eps * d, *args)[0]) / (2 * eps) for d in np.eye(3)]
    np.testing.assert_allclose(cox_loss(beta, *args)[1], numeric, atol=1e-6)


def test_cox_agrees_with_lifelines(survival):
    X, time, event = survival
    time = time + np.random.default_rng(1).uniform(0, 0.5, 300)  # break ties: lifelines uses Efron, we use Breslow
    model = RidgeCox(l2=0.0).fit(X, time, event)
    clipped = X.clip(model.low, model.high, axis=1)
    reference = CoxPHFitter().fit(clipped.assign(t=time, e=event), "t", "e")
    np.testing.assert_allclose(model.beta / model.std, reference.params_, rtol=1e-2, atol=1e-3)


def test_cox_preprocessing_uses_training_data_only(survival):
    X, time, event = survival
    model = RidgeCox().fit(X, time, event)
    alone = model.predict(X.iloc[[0]])
    with_outlier = model.predict(pd.concat([X.iloc[[0]], X.iloc[[1]] + 1e6]))
    assert alone[0] == pytest.approx(with_outlier[0])


def test_change_is_missing_without_second_visit():
    visits = pd.DataFrame({ID: ["a", "a", "a", "b"], "DAY": [-5, 0, 50, 0], "V": [3.0, 1.0, 2.0, 1.0]})
    out = baseline_last_change(visits, "DAY", "V", "v")
    assert out.loc["a", ["v_base", "v_last", "v_change"]].tolist() == [1.0, 2.0, 1.0]
    assert np.isnan(out.loc["b", "v_change"])


def test_validate_rejects_records_after_landmark():
    patients = pd.DataFrame({ID: ["a"]})
    tables = {name: pd.DataFrame({ID: ["a"], **{c: [0] for c in days}}) for name, days in DAY_COLUMNS.items()}
    validate(patients, tables)
    tables["VS"]["VSTESTDAY"] = 100
    with pytest.raises(ValueError, match="leakage"):
        validate(patients, tables)


def test_pairwise_gradient_matches_finite_differences(survival):
    X, time, event = survival
    first, second = np.nonzero((time[:, None] < time) & (event[:, None] == 1))
    args, beta, eps = (X.to_numpy(), first, second, 0.1), np.array([0.3, -0.2, 0.1]), 1e-6
    numeric = [(pairwise_loss(beta + eps * d, *args)[0] - pairwise_loss(beta - eps * d, *args)[0]) / (2 * eps) for d in np.eye(3)]
    np.testing.assert_allclose(pairwise_loss(beta, *args)[1], numeric, atol=1e-6)


def test_pairwise_model_ranks_earlier_events_higher(survival):
    X, time, event = survival
    assert cindex(time, event, PairwiseRidge(l2=0.01).fit(X, time, event).predict(X)) > 0.6


def test_martingale_residuals_sum_to_zero(survival):
    _, time, event = survival
    assert martingale_residuals(time, event).sum() == pytest.approx(0, abs=1e-9)
