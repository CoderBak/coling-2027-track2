"""Character alignment and splice construction for weak span labels."""

import difflib
import unicodedata as u

import numpy as np


def projection(text):
    code = []
    offset = []
    for i, c in enumerate(text):
        for letter in u.normalize("NFKD", c.casefold()):
            if letter.isalnum():
                code.append(letter)
                offset.append(i)
    return "".join(code), offset


def align(source, trans, operation, lang):
    """Source matches are imperfect evidence. Hide copied phrases from complete recompositions."""
    a, _ = projection(source)
    b, off = projection(trans)
    if not b or a == b:
        return None
    rewrite = operation in ("rebuild", "recast")
    y = np.full(len(trans), 2 if rewrite or operation == "ending" else 1, np.int8)
    common = difflib.SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks()
    for start, j, n in common:
        if n == 0:
            continue
        lo = 0 if j == 0 else off[j]
        hi = len(trans) if j + n == len(b) else off[j + n - 1] + 1
        if rewrite:
            if n >= (5 if lang == "zh" else 10):
                y[lo:hi] = -1
        elif n >= (3 if lang == "zh" else 7) or (n >= 2 and (not j or j + n == len(b))):
            y[lo:hi] = 0
        elif n >= (2 if lang == "zh" else 4):
            y[lo:hi] = -1
    # Cover long shared substrings even when the new version reorders its clauses.
    if rewrite:
        k = 5 if lang == "zh" else 10
        src = {a[i : i + k] for i in range(len(a) - k + 1)}
        for j in range(len(b) - k + 1):
            if b[j : j + k] in src:
                y[off[j] : off[j + k - 1] + 1] = -1
    if np.count_nonzero(y > 0) < (max(8, len(trans) // 4) if rewrite else 2):
        return None
    return y


def crop_point(s, fraction):
    target = round(len(s) * fraction)
    matches = [
        i + 1
        for i, ch in enumerate(s)
        if ch in ".?!。，；！？,،؛·:;" and abs(i - target) < len(s) * 0.08
    ]
    if not matches:
        matches = [
            i
            for i, ch in enumerate(s)
            if ch.isspace() and abs(i - target) < len(s) * 0.06
        ]
    return min(matches, key=lambda i: abs(i - target), default=target)


def splice(human, artificial, pattern, gen, lang):
    texts = {"H": human, "G": artificial}
    if len(pattern) == 2:
        fractions = [0.0, gen.uniform(0.20, 0.80), 1.0]
    else:
        fractions = [0.0, gen.uniform(0.18, 0.35), gen.uniform(0.62, 0.85), 1.0]
    parts = []
    labels = []
    for ix, src in enumerate(pattern):
        s, y = texts[src][ix % len(texts[src])]
        i = crop_point(s, fractions[ix]) if ix else 0
        j = crop_point(s, fractions[ix + 1]) if ix + 1 < len(pattern) else len(s)
        if ix:
            parts.append("" if lang == "zh" else " ")
            labels.append(np.full(len(parts[-1]), -1, np.int8))
        parts.append(s[i:j])
        labels.append(y[i:j])
    return "".join(parts), np.concatenate(labels)
