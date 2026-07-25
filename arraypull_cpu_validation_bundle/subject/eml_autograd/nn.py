"""
nn.py — minimal neural-network building blocks on top of the autograd engine.
Enough to train small MLPs on CPU for the problem bank (no GPU required).
"""

from __future__ import annotations

import numpy as np

from .engine import Tensor
from . import eml


class Module:
    def parameters(self):
        return []

    def __call__(self, x):
        return self.forward(x)

    def zero_grad(self):
        for p in self.parameters():
            p.zero_grad()


class Linear(Module):
    def __init__(self, in_features, out_features, bias=True, seed=None):
        rng = np.random.default_rng(seed)
        k = 1.0 / np.sqrt(in_features)
        self.W = Tensor(rng.uniform(-k, k, size=(in_features, out_features)))
        self.b = Tensor(np.zeros(out_features)) if bias else None

    def forward(self, x):
        out = x @ self.W
        if self.b is not None:
            out = out + self.b
        return out

    def parameters(self):
        return [self.W] + ([self.b] if self.b is not None else [])


_ACTS = {
    "relu": lambda t: t.relu(),
    "tanh": eml.tanh,
    "sigmoid": eml.sigmoid,
    "softplus": eml.softplus,
    "identity": lambda t: t,
}


class MLP(Module):
    def __init__(self, sizes, activation="tanh", seed=0):
        self.layers = []
        for i in range(len(sizes) - 1):
            self.layers.append(Linear(sizes[i], sizes[i + 1], seed=seed + i))
        self.act = _ACTS[activation]

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < len(self.layers) - 1:
                x = self.act(x)
        return x

    def parameters(self):
        ps = []
        for layer in self.layers:
            ps += layer.parameters()
        return ps


# --------------------------------------------------------------------- #
#  Losses
# --------------------------------------------------------------------- #
def mse_loss(pred, target):
    target = target if isinstance(target, Tensor) else Tensor(target, requires_grad=False)
    diff = pred - target
    return (diff * diff).mean()


def bce_loss(pred, target, eps=1e-7):
    """Binary cross-entropy; pred are probabilities in (0,1)."""
    target = target if isinstance(target, Tensor) else Tensor(target, requires_grad=False)
    p = pred
    return -(target * (p + eps).log() + (1.0 - target) * (1.0 - p + eps).log()).mean()
