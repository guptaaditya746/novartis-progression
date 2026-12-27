import numpy as np
import pandas as pd
import pytest

from novartis.adaptation import chance_of_target, effective_size, similarity_weights
from novartis.models import PairwiseRidge, RidgeCox


@pytest.fixture
def groups():
    rng = np.random.default_rng(0)
    train = pd.DataFrame(rng.normal(size=(600, 3)), columns=list("abc"))
    target = pd.DataFrame(rng.normal(size=(300, 3)), columns=list("abc"))
    target["a"] += 1.0
    return train, target


def test_weights_move_training_patients_towards_the_target(groups):
    train, target = groups
    chance, auc = chance_of_target(train, target)
    weight = similarity_weights(chance)
    assert auc > 0.7 and weight.mean() == pytest.approx(1)
    assert np.average(train["a"], weights=weight) > train["a"].mean() + 0.5
    gentle = similarity_weights(chance, power=0.5)
    assert effective_size(weight) < effective_size(gentle) < len(train)


def test_identical_groups_cannot_be_told_apart(groups):
    train, _ = groups
    _, auc = chance_of_target(train.iloc[:300], train.iloc[300:])
    assert abs(auc - 0.5) < 0.1


def test_weight_two_equals_a_repeated_patient(groups):
    X = groups[0]
    rng = np.random.default_rng(1)
    time, event = np.ceil(rng.exponential(np.exp(-X["a"])) * 50), rng.integers(0, 2, len(X))
    twice = np.arange(len(X)) < 100
    model, repeated = RidgeCox(), RidgeCox()
    model.fit(X, time, event, np.where(twice, 2.0, 1.0))
    # The scaler ignores weights, so use the same one for both fits.
    Z = model.scaler.transform(X)
    rows = np.concatenate([np.arange(len(X)), np.flatnonzero(twice)])
    result = repeated._optimise(Z[rows], np.asarray(time)[rows], event[rows].astype(float), np.ones(len(rows)))
    np.testing.assert_allclose(model.beta, result.x, atol=1e-4)
    with pytest.raises(NotImplementedError):
        PairwiseRidge().fit(X, time, event, np.where(twice, 2.0, 1.0))
