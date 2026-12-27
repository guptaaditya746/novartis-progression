import numpy as np
import pandas as pd
import pytest
import torch
from lifelines import CoxPHFitter
from lifelines.utils import concordance_index

from novartis.data import DAY_COLUMNS, ID, drop_invalid_rows, validate
from novartis.explain import permutation_importance, shap_values
from novartis.features import baseline_last_change, visit_path_features
from novartis.metric import cindex, competition_score
from novartis.models import PairwiseRidge, RidgeCox, XGBCox, cox_loss, horizon_weights, martingale_residuals, pairwise_loss
from novartis.neural import deephit_loss, torch_cox_loss
from novartis.validation import group_splits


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
    clipped = X.clip(model.scaler.low, model.scaler.high, axis=1)
    reference = CoxPHFitter().fit(clipped.assign(t=time, e=event), "t", "e")
    np.testing.assert_allclose(model.beta / model.scaler.std, reference.params_, rtol=1e-2, atol=1e-3)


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


def test_scoring_ignores_late_and_orphan_rows():
    patients = pd.DataFrame({ID: ["a"]})
    visits = pd.DataFrame({ID: ["a", "a", "b"], "ECOGDAY": [50, 100, 10], "ECOG": [0, 1, 1]})
    assert drop_invalid_rows("ECOG", visits, patients)["ECOGDAY"].tolist() == [50]


def test_horizon_weights():
    # Day 10 progressed, day 20 lost, days 30 and 40 still followed at the horizon of 25.
    label, weight = horizon_weights([10, 20, 30, 40], [1, 0, 1, 0], horizon=25)
    assert label.tolist() == [1, 0, 0, 0]
    # After day 20, one of three patients was lost, so the remaining two count 1.5 times.
    np.testing.assert_allclose(weight, [1, 0, 1.5, 1.5])


def test_deepsurv_loss_matches_cox_loss(survival):
    X, time, event = survival
    order = np.argsort(-time, kind="stable")
    beta = np.array([0.3, -0.2, 0.1])
    expected = cox_loss(beta, X.to_numpy()[order], time[order], event[order].astype(float), 0.0)[0]
    actual = torch_cox_loss(torch.tensor(X.to_numpy() @ beta), torch.tensor(time), torch.tensor(event))
    assert float(actual) == pytest.approx(expected)


def test_deephit_likelihood():
    p = torch.tensor([[0.2, 0.3, 0.5], [0.2, 0.3, 0.5]])
    # Progressed in bin 1 -> p = 0.3. Lost in bin 0 -> anything later, p = 0.8.
    loss = deephit_loss(p, torch.tensor([1, 0]), torch.tensor([1, 0]), torch.tensor([1.0, 0.0]), rank_weight=0.0)
    assert float(loss) == pytest.approx(-(np.log(0.3) + np.log(0.8)) / 2, abs=1e-6)


def test_group_splits_keep_groups_apart():
    X = pd.DataFrame({"AGEGROUP": [1, 5, 4, 2], "de_novo": [0, 1, 0, 1], "ecog_last": [0, np.nan, 1, 0]})
    for name, (train, valid) in group_splits(X).items():
        assert not set(train) & set(valid), name
    assert group_splits(X)["test on ECOG 0"][1].tolist() == [0, 3]


def test_shap_values_add_up_to_the_prediction(survival):
    X, time, event = survival
    model = XGBCox(rounds=30).fit(X, time, event)
    values, base = shap_values(model, X)
    np.testing.assert_allclose(values.sum(axis=1) + base, model.predict(X), atol=1e-4)


def test_permutation_importance_finds_the_real_signal(survival):
    X, time, event = survival
    X = X.assign(noise=np.random.default_rng(2).normal(size=len(X)))
    drops = permutation_importance(RidgeCox().fit(X, time, event), X, time, event)
    assert drops.idxmax() == "a" and drops["a"] > 0.05 and abs(drops["noise"]) < 0.02


def test_visit_path_counts_days_and_finds_a_decline():
    empty = pd.DataFrame({ID: pd.Series(dtype=str), "ECGDAY": [], "QTCFTIME": []})
    tables = {"ECOG": pd.DataFrame({ID: ["p", "p", "p"], "ECOGDAY": [0, 30, 60], "ECOG": [0, 1, 2]}),
              "VS": pd.DataFrame({ID: ["p", "p"], "VSTESTDAY": [0, 60], "HRTRATE": [70, 90], "SYSBP": [120, 120],
                                  "WEIGHT": [80, 72]}),
              "ECG": empty,
              "QS1": pd.DataFrame({ID: pd.Series(dtype=str), "QSDAY": [], "SCORE1": [], "SCORE2": [], "SCORE3": []}),
              "QS2": pd.DataFrame({ID: pd.Series(dtype=str), "QSDAY": [], "SCORE4": [], "SCORE5": []})}
    table, _ = visit_path_features(pd.DataFrame({ID: ["p", "never seen"]}), tables)
    seen, never = table.loc["p"], table.loc["never seen"]
    assert (seen["n_visit_days"], seen["last_visit_day"], seen["longest_gap"]) == (3, 60, 30)
    assert seen["ecog_slope"] == pytest.approx(1) and seen["weight_slope"] == pytest.approx(-0.05)
    assert seen["signs_of_decline"] == 3
    assert never["n_visit_days"] == 0 and np.isnan(never["last_visit_day"])
