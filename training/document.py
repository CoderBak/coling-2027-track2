"""Reference sampler, views and objective of the final paired training stage."""

import hashlib
import json
import math
import random

import numpy as np
import torch
from torch.nn import functional as F

BATCH = 16
SEED = 20261224


def rng(*keys):
    return random.Random(hashlib.sha256(json.dumps([SEED, *keys]).encode()).hexdigest())


def plan(indices, seed=SEED):
    g = np.random.default_rng(seed)
    sib = np.array([g.permutation(5) + 1 for i in indices])
    for ep in range(5):
        order = g.permutation(len(indices))
        for ix in np.array_split(order, math.ceil(len(order) / BATCH)):
            pair = np.stack([6 * indices[ix], 6 * indices[ix] + sib[ix, ep]], axis=1)
            yield ep + 1, pair.flatten()


def terms(z, n, extra, rank_weight=0.20, cons=0.10):
    h, a = z[:n].reshape(-1, 2).unbind(dim=1)
    ce = (F.softplus(h) + F.softplus(-a)).mean() * 0.5
    rank = F.softplus(1 + h - a).mean()
    consistency = z.new_zeros(())
    if len(extra):
        target = z[extra]
        aug = z[n:]
        # Symmetric KL for Bernoulli probabilities. Also supervise each transformed view.
        consistency = ((target.sigmoid() - aug.sigmoid()) * (target - aug)).mean() * 0.5
        aug_ce = F.binary_cross_entropy_with_logits(aug, (extra % 2).float())
        ce = (n * ce + len(extra) * aug_ce) / (n + len(extra))
    return ce + rank_weight * rank + cons * consistency, torch.stack(
        [ce, rank, consistency]
    ).detach()


def training_views(pair, step, seed=SEED):
    n = len(pair)
    r = rng("view", step, seed)
    choices = ["canonical", "light", "strict", "plain"]
    keys = r.choices(choices, [0.55, 0.10, 0.20, 0.15], k=n)
    extra = r.sample(list(range(0, n, 2)), 4) + r.sample(list(range(1, n, 2)), 4)
    keys.extend(r.choice([k for k in choices if k != keys[i]]) for i in extra)
    return keys, extra
