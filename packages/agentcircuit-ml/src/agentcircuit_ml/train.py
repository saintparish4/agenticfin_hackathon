"""Train all advisory models on a synthetic graph with a fixed seed.

    python -m agentcircuit_ml.train   # rewrites weights.json

Synthetic only: normal accounts make sparse random payments, and mule rings
pass funds around in loops with fan-in from victims. The weights reflect that
toy generator, not real fraud.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any

from agentcircuit_ml.models import (
    FEATURES, _sigmoid, forest_predict, gnn_embed, gnn_predict, mlp_predict, neighbours, node_features,
)

SEED = 7
WEIGHTS = Path(__file__).with_name("weights.json")


def synthetic_graph(rng: random.Random, n_normal: int = 160, n_rings: int = 8, ring_size: int = 4):
    accounts = [f"n{i}" for i in range(n_normal)]
    labels = {a: 0 for a in accounts}
    edges = []
    for a in accounts:
        for _ in range(rng.randint(0, 4)):
            b = rng.choice(accounts)
            if b != a:
                edges.append({"src": a, "dst": b, "amount_cents": rng.randint(500, 50_000)})
    for r in range(n_rings):
        ring = [f"m{r}_{i}" for i in range(ring_size)]
        for m in ring:
            labels[m] = 1
        accounts += ring
        amount = rng.randint(100_000, 900_000)
        for _ in range(rng.randint(2, 4)):
            for i, m in enumerate(ring):
                edges.append({"src": m, "dst": ring[(i + 1) % ring_size],
                              "amount_cents": int(amount * rng.uniform(0.9, 1.0))})
        for _ in range(rng.randint(3, 8)):
            victim = rng.choice(accounts[:n_normal])
            edges.append({"src": victim, "dst": rng.choice(ring), "amount_cents": rng.randint(20_000, 200_000)})
    return accounts, edges, labels


def train_forest(rng, X, y, n_trees=25):
    forest = []
    n = len(X)
    for _ in range(n_trees):
        idx = [rng.randrange(n) for _ in range(n)]
        best = None
        for f in rng.sample(range(len(FEATURES)), 3):
            values = sorted({X[i][f] for i in idx})
            for t in values[:: max(1, len(values) // 20)]:
                left = [y[i] for i in idx if X[i][f] <= t]
                right = [y[i] for i in idx if X[i][f] > t]
                if not left or not right:
                    continue
                pl, pr = sum(left) / len(left), sum(right) / len(right)
                gini = len(left) * pl * (1 - pl) + len(right) * pr * (1 - pr)
                if best is None or gini < best[0]:
                    best = (gini, f, t, pl, pr)
        if best:
            forest.append({"f": best[1], "t": best[2], "left": best[3], "right": best[4]})
    return forest


def _logistic_sgd(rng, Z, y, epochs=300, lr=0.1):
    w = [rng.uniform(-0.1, 0.1) for _ in Z[0]]
    b = 0.0
    for _ in range(epochs):
        for i in rng.sample(range(len(Z)), len(Z)):
            p = _sigmoid(sum(wi * zi for wi, zi in zip(w, Z[i])) + b)
            g = p - y[i]
            w = [wi - lr * g * zi for wi, zi in zip(w, Z[i])]
            b -= lr * g
    return w, b


def train_mlp(rng, X, y, hidden=8):
    # Random hidden layer, trained output layer (extreme-learning-machine style).
    W1 = [[rng.gauss(0, 1) for _ in FEATURES] for _ in range(hidden)]
    b1 = [rng.gauss(0, 0.5) for _ in range(hidden)]
    H = [[max(0.0, sum(wi * xi for wi, xi in zip(row, x)) + b) for row, b in zip(W1, b1)] for x in X]
    W2, b2 = _logistic_sgd(rng, H, y)
    return {"W1": W1, "b1": b1, "W2": W2, "b2": b2}


def train_gnn(rng, feats, nb, labels, hidden=8):
    w: dict[str, Any] = {
        "Wg": [[rng.gauss(0, 1 / math.sqrt(2 * len(FEATURES))) for _ in range(2 * len(FEATURES))] for _ in range(hidden)],
        "bg": [0.0] * hidden,
    }
    emb = gnn_embed(w, feats, nb)
    accs = sorted(emb)
    w["Wo"], w["bo"] = _logistic_sgd(rng, [emb[a] for a in accs], [labels[a] for a in accs])
    return w


def train() -> dict[str, Any]:
    rng = random.Random(SEED)
    accounts, edges, labels = synthetic_graph(rng)
    feats = node_features(edges, accounts)
    accs = sorted(accounts)
    X = [feats[a] for a in accs]
    y = [labels[a] for a in accs]
    weights = {
        "version": f"synthetic-seed{SEED}",
        "trained_on": "synthetic graph only; not validated on real data",
        "forest": train_forest(rng, X, y),
        "mlp": train_mlp(rng, X, y),
        "gnn": train_gnn(rng, feats, neighbours(edges), labels),
    }
    # Training-set accuracy on the synthetic data, recorded for transparency.
    emb = gnn_embed(weights["gnn"], feats, neighbours(edges))
    weights["synthetic_train_accuracy"] = {
        "forest": sum((forest_predict(weights["forest"], x) >= 0.5) == bool(t) for x, t in zip(X, y)) / len(y),
        "mlp": sum((mlp_predict(weights["mlp"], x) >= 0.5) == bool(t) for x, t in zip(X, y)) / len(y),
        "gnn": sum((gnn_predict(weights["gnn"], emb[a]) >= 0.5) == bool(labels[a]) for a in accs) / len(y),
    }
    return weights


if __name__ == "__main__":
    w = train()
    WEIGHTS.write_text(json.dumps(w, indent=1))
    print("wrote", WEIGHTS, w["synthetic_train_accuracy"])
