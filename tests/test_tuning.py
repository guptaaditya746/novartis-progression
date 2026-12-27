import numpy as np
import pandas as pd
import pytest

pytest.importorskip("optuna")

from novartis.tuning import CURRENT, build, gate, tune


def test_search_starts_from_the_current_settings_and_builds_a_model():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(150, 3)), columns=list("abc"))
    time, event = np.ceil(rng.exponential(np.exp(-X["a"].to_numpy())) * 50), rng.integers(0, 2, 150)
    study = tune(X, time, event, trials=2, repeats=1)
    assert study.trials[0].params == CURRENT
    assert study.best_value >= study.trials[0].value
    assert build(study.best_params).fit(X, time, event).predict(X).shape == (150,)


def test_gate_needs_every_check():
    good, lucky, small = ({"gain": 0.01, "low": 0.004, "high": 0.02}, {"gain": 0.01, "low": -0.001, "high": 0.02},
                          {"gain": 0.002, "low": 0.001, "high": 0.003})
    assert gate(good, good)[0]
    assert not gate(lucky, good)[0] and not gate(good, lucky)[0] and not gate(small, good)[0]
