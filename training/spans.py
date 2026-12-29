"""Reference objectives for the published adapters.

Pass logits from a complete update. For gradient accumulation split the
summed losses using the same global denominators before adding gradients.
The span target functions are adapted from Anagram (see notices/Anagram-MIT.txt).
"""

import math

import numpy as np
import torch.nn.functional as F

IGNORE = -100


def window_targets(gold, tallies):
    """Span order is human, assisted, generated. Tallies count characters per token."""
    counts = tallies.sum(axis=0, dtype=np.int64)
    total = counts.sum()
    share = round(14 * (counts[2] + 0.5 * counts[1]) / total) if total else IGNORE
    votes = np.bincount(gold[gold >= 0], minlength=3)
    n = votes.sum()
    mixed = int(100 * (n - votes.max()) > 15 * n) if n else IGNORE
    return share, mixed


def cosine(update, total, warmup_fraction):
    warmup = max(1, round(warmup_fraction * total))
    progress = min(1.0, (update - warmup) / max(1, total - warmup))
    if update < warmup:
        return (update + 1) / warmup
    return 0.1 + 0.45 * (1 + math.cos(math.pi * progress))


def _mean(logits, target):
    cost = F.cross_entropy(
        logits.flatten(0, -2), target.flatten(), ignore_index=IGNORE, reduction="sum"
    )
    return cost / (target != IGNORE).sum().clamp_min(1)


def span_loss(
    share_logits, shares, token_logits=None, labels=None, mix_logits=None, mixed=None
):
    """Stage one uses share only. Later stages add second-copy token and mixture losses."""
    loss = _mean(share_logits, shares)
    if all(x is None for x in (token_logits, labels, mix_logits, mixed)):
        return loss
    if any(x is None for x in (token_logits, labels, mix_logits, mixed)):
        raise ValueError("Both token and mixture logits and targets are required")
    loss = loss + _mean(token_logits, labels)
    return loss + _mean(mix_logits, mixed)
