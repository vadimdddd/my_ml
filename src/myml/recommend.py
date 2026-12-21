"""Classical recommenders. Owned by the my_ml package."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from myml.demo_data import ratings, transactions


def run_popularity() -> dict[str, Any]:
    frame = ratings()
    top = (
        frame.groupby("item")["rating"].sum().sort_values(ascending=False).index.tolist()
    )
    return {
        "task": "recommend",
        "metrics": {"top_item_score": float(frame.groupby("item")["rating"].sum().max())},
        "notes": [f"top_items={top[:3]}"],
    }


def run_item_knn() -> dict[str, Any]:
    frame = ratings()
    matrix = frame.pivot_table(index="user", columns="item", values="rating", fill_value=0)
    sim = cosine_similarity(matrix.T)
    sim_df = pd.DataFrame(sim, index=matrix.columns, columns=matrix.columns)
    user = matrix.index[0]
    liked = matrix.loc[user]
    liked_items = liked[liked > 0].index.tolist()
    scores = sim_df[liked_items].mean(axis=1).sort_values(ascending=False)
    recs = [item for item in scores.index if item not in liked_items][:3]
    return {
        "task": "recommend",
        "metrics": {"n_recs": len(recs)},
        "notes": [f"user={user}", f"recs={recs}"],
    }


def run_content_tfidf() -> dict[str, Any]:
    frame = ratings()
    items = frame.drop_duplicates("item")[["item", "item_text"]]
    vec = TfidfVectorizer()
    x = vec.fit_transform(items["item_text"])
    sim = cosine_similarity(x)
    query = 0
    order = np.argsort(sim[query])[::-1]
    recs = [items.iloc[i]["item"] for i in order if i != query][:3]
    return {
        "task": "recommend",
        "metrics": {"n_recs": len(recs)},
        "notes": [f"seed={items.iloc[query]['item']}", f"recs={recs}"],
    }


def run_als() -> dict[str, Any]:
    frame = ratings()
    matrix = frame.pivot_table(index="user", columns="item", values="rating", fill_value=0)
    r = matrix.to_numpy(dtype=float)
    n_users, n_items = r.shape
    rank = 3
    rng = np.random.default_rng(42)
    users = rng.normal(0, 0.1, size=(n_users, rank))
    items = rng.normal(0, 0.1, size=(n_items, rank))
    reg = 0.1
    for _ in range(8):
        for i in range(n_users):
            a = items.T @ items + reg * np.eye(rank)
            users[i] = np.linalg.solve(a, items.T @ r[i])
        for j in range(n_items):
            a = users.T @ users + reg * np.eye(rank)
            items[j] = np.linalg.solve(a, users.T @ r[:, j])
    recon = users @ items.T
    mae = float(np.mean(np.abs(recon - r)))
    user = 0
    scores = recon[user]
    liked = set(np.where(r[user] > 0)[0])
    recs = [matrix.columns[j] for j in np.argsort(scores)[::-1] if j not in liked][:3]
    return {
        "task": "recommend",
        "metrics": {"mae_recon": round(mae, 4), "n_recs": len(recs)},
        "notes": [f"recs={recs}"],
    }


def run_apriori() -> dict[str, Any]:
    baskets = [set(row) for row in transactions()]
    n = len(baskets)
    items = sorted({item for basket in baskets for item in basket})
    support = {}
    for item in items:
        support[frozenset([item])] = sum(item in basket for basket in baskets) / n
    pairs = []
    for i, left in enumerate(items):
        for right in items[i + 1 :]:
            key = frozenset([left, right])
            support[key] = sum(left in basket and right in basket for basket in baskets) / n
            if support[key] >= 0.25:
                conf = support[key] / max(support[frozenset([left])], 1e-9)
                pairs.append((left, right, support[key], conf))
    pairs.sort(key=lambda row: (-row[3], -row[2]))
    top = pairs[0] if pairs else ("", "", 0.0, 0.0)
    return {
        "task": "association",
        "metrics": {
            "n_rules": len(pairs),
            "top_support": round(float(top[2]), 4),
            "top_confidence": round(float(top[3]), 4),
        },
        "notes": [f"top_rule={top[0]}->{top[1]}"],
    }
