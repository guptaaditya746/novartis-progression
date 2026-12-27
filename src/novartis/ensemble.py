"""Many small neural survival networks trained side by side, on a GPU if there is one.

Every weight has an extra "network" dimension, so 64 networks cost about as much time as one.
Inside, data has the shape (patients, networks, features): patients first, as Captum expects.
"""
import numpy as np
import torch
from torch import nn

from .models import Standardiser


def ensemble_cox_loss(risk, time, event):
    """Cox loss of each network. risk has shape (patients, networks); the same Breslow loss as models.cox_loss."""
    order = torch.argsort(-time, stable=True)
    risk, time, event = risk[order], time[order], event[order].to(risk.dtype)
    end = torch.searchsorted(-time, -time, right=True) - 1
    return -(event[:, None] * (risk - torch.logcumsumexp(risk, 0)[end])).sum(0) / event.sum()


class ParallelLinear(nn.Module):
    """One separate linear layer per network, with PyTorch's usual starting values."""

    def __init__(self, networks, inputs, outputs):
        super().__init__()
        bound = inputs**-0.5
        self.weight = nn.Parameter(torch.empty(networks, inputs, outputs).uniform_(-bound, bound))
        self.bias = nn.Parameter(torch.empty(networks, outputs).uniform_(-bound, bound))

    def forward(self, x):
        return torch.einsum("nsi,sio->nso", x, self.weight) + self.bias


class ParallelMLP(nn.Module):
    """The DeepSurv network. SELU is written as a scaled ELU, because Captum's DeepLift knows ELU but not SELU."""

    def __init__(self, features, networks=64, hidden=32, dropout=0.4):
        super().__init__()
        self.networks = networks
        self.first, self.last = ParallelLinear(networks, features, hidden), ParallelLinear(networks, hidden, 1)
        self.bend, self.dropout = nn.ELU(alpha=1.6732632), nn.Dropout(dropout)

    def each(self, x):
        """Risk from every network: (patients, networks)."""
        x = x[:, None].expand(-1, self.networks, -1)
        return self.last(self.dropout(1.0507010 * self.bend(self.first(x))))[..., 0]

    def forward(self, x):
        return self.each(x).mean(1)


class ParallelAdditive(nn.Module):
    """Neural additive model: a tiny network per feature, and the risk is the sum of their outputs.

    A feature can only act through its own curve, so the curves are the whole model and nothing is hidden.
    """

    def __init__(self, features, networks=64, hidden=16, dropout=0.2):
        super().__init__()
        self.networks = networks
        self.scale = nn.Parameter(torch.randn(networks, features, hidden))
        self.shift = nn.Parameter(torch.randn(networks, features, hidden))
        self.out = nn.Parameter(torch.randn(networks, features, hidden) / hidden)
        self.bend, self.dropout = nn.ELU(), nn.Dropout(dropout)

    def curves(self, x):
        """Each feature's contribution, relative to an average patient: (patients, networks, features)."""
        def raw(z):
            return (self.bend(z[:, None, :, None] * self.scale + self.shift) * self.out).sum(-1)
        return raw(x) - raw(torch.zeros_like(x[:1]))

    def each(self, x):
        return self.dropout(self.curves(x)).sum(-1)  # dropping whole curves stops the model from leaning on one feature

    def forward(self, x):
        return self.each(x).mean(1)


class NeuralEnsemble:
    """Same interface as the other models. Epochs are fixed in advance, as in neural.py."""

    def __init__(self, network=ParallelMLP, networks=64, epochs=80, lr=0.005, weight_decay=0.05, seed=0):
        self.network, self.networks, self.epochs = network, networks, epochs
        self.lr, self.weight_decay, self.seed = lr, weight_decay, seed
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    def tensor(self, X):
        return torch.tensor(self.scaler.transform(X), dtype=torch.float32, device=self.device)

    def fit(self, X, time, event):
        self.scaler = Standardiser().fit(X)
        Z = self.tensor(X)
        time = torch.tensor(np.asarray(time, float), device=self.device)
        event = torch.tensor(np.asarray(event, int), device=self.device)
        torch.manual_seed(self.seed)
        self.net = self.network(Z.shape[1], self.networks).to(self.device)
        optimiser = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        for _ in range(self.epochs):
            optimiser.zero_grad()
            # Networks share no weights, so summing their losses trains each one on its own.
            ensemble_cox_loss(self.net.each(Z), time, event).sum().backward()
            optimiser.step()
        self.net.eval()
        return self

    @torch.no_grad()
    def predict(self, X):
        return self.net(self.tensor(X)).cpu().numpy()
