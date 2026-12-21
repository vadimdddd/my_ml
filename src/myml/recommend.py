"""Classical recommenders. Owned by the my_ml package."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from myml.demo_data import ratings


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
