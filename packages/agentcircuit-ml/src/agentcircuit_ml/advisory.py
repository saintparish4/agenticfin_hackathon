"""Advisory API used by the investigator tools.

Everything returned here is labelled UNVERIFIED and advisory. Enforcement
never reads these scores.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

from agentcircuit_ml.models import (
    FEATURES, cosine, forest_predict, gnn_embed, gnn_predict, mlp_predict, neighbours, node_features,
)

WEIGHTS = Path(__file__).with_name("weights.json")


@lru_cache(maxsize=1)
def _weights() -> dict[str, Any]:
    return json.loads(WEIGHTS.read_text())


def fraud_scores(edges: Iterable[dict[str, Any]], accounts: Iterable[str], account_id: str) -> dict[str, Any]:
    edges = list(edges)
    accounts = list(accounts)
    w = _weights()
    feats = node_features(edges, accounts)
    if account_id not in feats:
        raise KeyError("unknown account")
    emb = gnn_embed(w["gnn"], feats, neighbours(edges))
    x = feats[account_id]
    return {
        "account_id": account_id,
        "scores": {
            "random_forest": round(forest_predict(w["forest"], x), 4),
            "mlp": round(mlp_predict(w["mlp"], x), 4),
            "gnn": round(gnn_predict(w["gnn"], emb[account_id]), 4),
        },
        "features": dict(zip(FEATURES, (round(v, 4) for v in x))),
        "model_version": w["version"],
        "status": "UNVERIFIED",
        "note": "synthetic-trained advisory score; not used for enforcement",
    }


def similar_accounts(edges: Iterable[dict[str, Any]], accounts: Iterable[str], account_id: str, *, k: int = 5) -> dict[str, Any]:
    """Exact (brute-force) cosine search over GNN embeddings."""
    edges = list(edges)
    w = _weights()
    feats = node_features(edges, list(accounts))
    if account_id not in feats:
        raise KeyError("unknown account")
    emb = gnn_embed(w["gnn"], feats, neighbours(edges))
    target = emb[account_id]
    ranked = sorted(
        ((cosine(target, v), a) for a, v in emb.items() if a != account_id),
        key=lambda t: (-t[0], t[1]),
    )[: max(1, min(k, 10))]
    return {
        "account_id": account_id,
        "neighbours": [{"account_id": a, "cosine": round(s, 4)} for s, a in ranked],
        "search": "exact_cosine",
        "model_version": w["version"],
        "status": "UNVERIFIED",
    }
