"""Dimensionality reduction demos. Owned by the my_ml package."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.decomposition import NMF, PCA, TruncatedSVD
from sklearn.manifold import TSNE
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from myml.demo_data import blobs, tabular_classification, texts
from sklearn.feature_extraction.text import TfidfVectorizer


def run_pca() -> dict[str, Any]:
    x, _ = tabular_classification()
    x_num = StandardScaler().fit_transform(x.drop(columns=["city"]))
    pca = PCA(n_components=3, random_state=42)
    pca.fit(x_num)
    return {
        "task": "dimred",
        "metrics": {
            "explained_var": round(float(pca.explained_variance_ratio_.sum()), 4)
        },
    }


def run_svd_lsa() -> dict[str, Any]:
    docs, _ = texts()
    x = TfidfVectorizer().fit_transform(docs)
    svd = TruncatedSVD(n_components=2, random_state=42)
    svd.fit(x)
    return {
        "task": "dimred",
        "metrics": {
            "explained_var": round(float(svd.explained_variance_ratio_.sum()), 4)
        },
    }


def run_nmf() -> dict[str, Any]:
    x, _ = tabular_classification()
    x_num = MinMaxScaler().fit_transform(x.drop(columns=["city"]))
    nmf = NMF(n_components=3, random_state=42, max_iter=400)
    nmf.fit(x_num)
    return {
        "task": "dimred",
        "metrics": {"recon_err": round(float(nmf.reconstruction_err_), 4)},
    }


def run_tsne() -> dict[str, Any]:
    x = StandardScaler().fit_transform(blobs())
    emb = TSNE(n_components=2, random_state=42, perplexity=20).fit_transform(x)
    spread = float(np.mean(np.std(emb, axis=0)))
    return {"task": "dimred", "metrics": {"embedding_spread": round(spread, 4)}}
