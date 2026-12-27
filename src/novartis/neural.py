"""Small neural survival models. Epochs are fixed in advance: picking the best epoch on the
validation fold would leak its labels into the score."""
import numpy as np
import torch
from torch import nn

from .models import Standardiser


def torch_cox_loss(risk, time, event):
    """Same Breslow loss as models.cox_loss, with gradients from autograd."""
    order = torch.argsort(-time, stable=True)
    risk, time, event = risk[order], time[order], event[order].to(risk.dtype)
    end = torch.searchsorted(-time, -time, right=True) - 1
    return -(event * (risk - torch.logcumsumexp(risk, 0)[end])).sum() / event.sum()


def deephit_loss(p, bins, event, time, rank_weight=0.5, sigma=0.2):
    """Likelihood of the observed bin, plus a penalty when an earlier patient gets less early risk."""
    rows = torch.arange(len(p))
    cdf = p.cumsum(1)
    seen = torch.where(event == 1, p[rows, bins], 1 - cdf[rows, bins])
    loss = -torch.log(seen.clamp_min(1e-6)).mean()
    if rank_weight:
        by_then = cdf[:, bins].T  # row i, column j: chance that patient j progressed by patient i's bin
        gap = by_then[rows, rows][:, None] - by_then
        usable = (event[:, None] == 1) & (time[:, None] < time)
        loss = loss + rank_weight * torch.exp(-gap / sigma)[usable].mean()
    return loss


class NeuralModel:
    """Shared training loop: one hidden layer, strong regularisation, averaged over seeds."""

    outputs = 1

    def __init__(self, hidden=32, dropout=0.4, epochs=80, lr=0.005, weight_decay=0.05, seeds=3):
        self.hidden, self.dropout, self.epochs, self.lr = hidden, dropout, epochs, lr
        self.weight_decay, self.seeds = weight_decay, seeds

    def fit(self, X, time, event):
        self.scaler = Standardiser().fit(X)
        Z = torch.tensor(self.scaler.transform(X), dtype=torch.float32)
        time, event = np.asarray(time, float), np.asarray(event, int)
        targets = self._targets(time, event)
        self.networks = []
        for seed in range(self.seeds):
            torch.manual_seed(seed)
            net = nn.Sequential(nn.Linear(Z.shape[1], self.hidden), nn.SELU(), nn.Dropout(self.dropout),
                                nn.Linear(self.hidden, self.outputs))
            optimiser = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
            for _ in range(self.epochs):
                optimiser.zero_grad()
                self._loss(net(Z), *targets).backward()
                optimiser.step()
            self.networks.append(net.eval())
        return self

    @torch.no_grad()
    def predict(self, X):
        Z = torch.tensor(self.scaler.transform(X), dtype=torch.float32)
        return torch.stack([self._risk(net(Z)) for net in self.networks]).mean(0).numpy()


class DeepSurv(NeuralModel):
    """The Cox model with a neural network in place of the linear score."""

    def _targets(self, time, event):
        return torch.tensor(time), torch.tensor(event)

    def _loss(self, output, time, event):
        return torch_cox_loss(output[:, 0], time, event)

    def _risk(self, output):
        return output[:, 0]


class DeepHit(NeuralModel):
    """Predicts a full distribution over time bins, with no proportional-hazards assumption."""

    outputs = 10

    def _targets(self, time, event):
        edges = np.quantile(time[event == 1], np.linspace(0, 1, self.outputs)[1:])
        bins = np.searchsorted(edges, time, side="left")
        return torch.tensor(bins), torch.tensor(event), torch.tensor(time)

    def _loss(self, output, bins, event, time):
        return deephit_loss(output.softmax(1), bins, event, time)

    def _risk(self, output):
        return output.softmax(1).cumsum(1).sum(1)  # more probability in early bins gives a higher sum
