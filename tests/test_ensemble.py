import numpy as np
import pandas as pd
import pytest
import torch

from novartis.ensemble import NeuralEnsemble, ParallelAdditive, ParallelMLP, ensemble_cox_loss
from novartis.metric import cindex
from novartis.neural import torch_cox_loss


@pytest.fixture
def survival():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(300, 3)), columns=list("abc"))
    return X, np.ceil(rng.exponential(np.exp(-X["a"].to_numpy())) * 20), rng.integers(0, 2, 300)


def test_loss_of_each_network_matches_the_single_version(survival):
    _, time, event = survival
    time, event = torch.tensor(time), torch.tensor(event)
    risk = torch.randn(300, 4)
    expected = torch.stack([torch_cox_loss(risk[:, i], time, event) for i in range(4)])
    torch.testing.assert_close(ensemble_cox_loss(risk, time, event), expected)


def test_networks_do_not_influence_each_other(survival):
    X, time, event = survival
    net = ParallelMLP(3, networks=4)
    loss = ensemble_cox_loss(net.each(torch.tensor(X.to_numpy(), dtype=torch.float32)), torch.tensor(time), torch.tensor(event))
    loss[0].backward()
    assert net.first.weight.grad[0].abs().sum() > 0 and net.first.weight.grad[1:].abs().sum() == 0


@pytest.mark.parametrize("network", [ParallelMLP, ParallelAdditive])
def test_ensembles_learn_the_signal(survival, network):
    X, time, event = survival
    model = NeuralEnsemble(network, networks=4).fit(X.iloc[:200], time[:200], event[:200])
    assert cindex(time[200:], event[200:], model.predict(X.iloc[200:])) > 0.65


def test_additive_curves_add_up_to_the_risk(survival):
    X, time, event = survival
    model = NeuralEnsemble(ParallelAdditive, networks=4).fit(X, time, event)
    total = model.net.curves(model.tensor(X)).sum(-1).mean(1).detach().cpu().numpy()
    np.testing.assert_allclose(total, model.predict(X), atol=1e-5)
