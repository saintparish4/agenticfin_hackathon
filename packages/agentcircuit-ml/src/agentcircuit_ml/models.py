"""Small pure-Python models: features, Random Forest (of stumps), MLP and a
one-layer GraphSAGE-style GNN. No numpy, so the package installs anywhere.

All weights are trained on synthetic data (see train.py). They are NOT
validated on real payment data. Every output is advisory.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Iterable

FEATURES = [
    "out_count", "in_count", "log_out_amount", "log_in_amount",
    "distinct_out", "distinct_in", "pass_through", "reciprocity",
]


def _sigmoid(x: float) -> float:
    if x < -60:
        return 0.0
    if x > 60:
        return 1.0
    return 1.0 / (1.0 + math.exp(-x))


def node_features(edges: Iterable[dict[str, Any]], accounts: Iterable[str]) -> dict[str, list[float]]:
    out_n: dict[str, int] = defaultdict(int)
    in_n: dict[str, int] = defaultdict(int)
    out_amt: dict[str, int] = defaultdict(int)
    in_amt: dict[str, int] = defaultdict(int)
    outs: dict[str, set[str]] = defaultdict(set)
    ins: dict[str, set[str]] = defaultdict(set)
    for e in edges:
        s, d, a = e["src"], e["dst"], int(e["amount_cents"])
        out_n[s] += 1
        in_n[d] += 1
        out_amt[s] += a
        in_amt[d] += a
        outs[s].add(d)
        ins[d].add(s)
    feats = {}
    for acc in accounts:
        pt = min(out_amt[acc], in_amt[acc]) / max(out_amt[acc], in_amt[acc], 1)
        recip = len(outs[acc] & ins[acc]) / max(len(outs[acc] | ins[acc]), 1)
        feats[acc] = [
            math.log1p(out_n[acc]), math.log1p(in_n[acc]),
            math.log1p(out_amt[acc] / 100) / 10, math.log1p(in_amt[acc] / 100) / 10,
            math.log1p(len(outs[acc])), math.log1p(len(ins[acc])), pt, recip,
        ]
    return feats


def neighbours(edges: Iterable[dict[str, Any]]) -> dict[str, set[str]]:
    nb: dict[str, set[str]] = defaultdict(set)
    for e in edges:
        nb[e["src"]].add(e["dst"])
        nb[e["dst"]].add(e["src"])
    return nb


# ----------------------------------------------------------------------- forest


def forest_predict(forest: list[dict[str, Any]], x: list[float]) -> float:
    votes = [t["left"] if x[t["f"]] <= t["t"] else t["right"] for t in forest]
    return sum(votes) / len(votes)


# -------------------------------------------------------------------------- MLP


def mlp_predict(w: dict[str, Any], x: list[float]) -> float:
    h = [max(0.0, sum(wi * xi for wi, xi in zip(row, x)) + b) for row, b in zip(w["W1"], w["b1"])]
    return _sigmoid(sum(wi * hi for wi, hi in zip(w["W2"], h)) + w["b2"])


# -------------------------------------------------------------------------- GNN


def gnn_embed(w: dict[str, Any], feats: dict[str, list[float]], nb: dict[str, set[str]]) -> dict[str, list[float]]:
    dim = len(next(iter(feats.values()))) if feats else len(FEATURES)
    emb = {}
    for acc, x in feats.items():
        ns = [feats[n] for n in nb.get(acc, ()) if n in feats]
        mean = [sum(col) / len(ns) for col in zip(*ns)] if ns else [0.0] * dim
        z = x + mean
        emb[acc] = [max(0.0, sum(wi * zi for wi, zi in zip(row, z)) + b) for row, b in zip(w["Wg"], w["bg"])]
    return emb


def gnn_predict(w: dict[str, Any], h: list[float]) -> float:
    return _sigmoid(sum(wi * hi for wi, hi in zip(w["Wo"], h)) + w["bo"])


def cosine(a: list[float], b: list[float]) -> float:
    na = math.sqrt(sum(x * x for x in a))
    nb_ = math.sqrt(sum(x * x for x in b))
    if na == 0 or nb_ == 0:
        return 0.0
    return sum(x * y for x, y in zip(a, b)) / (na * nb_)
