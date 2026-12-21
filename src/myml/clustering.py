"""Classical clustering demos. Owned by the my_ml package."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.cluster import HDBSCAN, Birch, DBSCAN, AgglomerativeClustering, KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from myml.demo_data import blobs, moons


def _blob_labels(n: int = 360) -> np.ndarray:
    return np.repeat([0, 1, 2], n // 3)


def run_kmeans() -> dict[str, Any]:
    x = StandardScaler().fit_transform(blobs())
    labels = KMeans(n_clusters=3, n_init=10, random_state=42).fit_predict(x)
    return {
        "task": "clustering",
        "metrics": {
            "silhouette": round(float(silhouette_score(x, labels)), 4),
            "ari_vs_blobs": round(float(adjusted_rand_score(_blob_labels(), labels)), 4),
        },
    }


def run_dbscan() -> dict[str, Any]:
    x = StandardScaler().fit_transform(moons())
    labels = DBSCAN(eps=0.25, min_samples=5).fit_predict(x)
    n_clusters = len(set(labels) - {-1})
    sil = (
        float(silhouette_score(x[labels >= 0], labels[labels >= 0]))
        if n_clusters > 1
        else 0.0
    )
    return {
        "task": "clustering",
        "metrics": {"n_clusters": n_clusters, "silhouette": round(sil, 4)},
    }


def run_agglomerative() -> dict[str, Any]:
    x = StandardScaler().fit_transform(blobs())
    labels = AgglomerativeClustering(n_clusters=3, linkage="ward").fit_predict(x)
    return {
        "task": "clustering",
        "metrics": {
            "silhouette": round(float(silhouette_score(x, labels)), 4),
            "ari_vs_blobs": round(float(adjusted_rand_score(_blob_labels(), labels)), 4),
        },
    }


def run_gaussian_mixture() -> dict[str, Any]:
    x = StandardScaler().fit_transform(blobs())
    labels = GaussianMixture(n_components=3, random_state=42).fit_predict(x)
    return {
        "task": "clustering",
        "metrics": {
            "silhouette": round(float(silhouette_score(x, labels)), 4),
            "ari_vs_blobs": round(float(adjusted_rand_score(_blob_labels(), labels)), 4),
        },
    }


def run_hdbscan() -> dict[str, Any]:
    x = StandardScaler().fit_transform(blobs())
    labels = HDBSCAN(min_cluster_size=12, copy=False).fit_predict(x)
    n_clusters = len(set(labels) - {-1})
    sil = (
        float(silhouette_score(x[labels >= 0], labels[labels >= 0]))
        if n_clusters > 1
        else 0.0
    )
    return {
        "task": "clustering",
        "metrics": {
            "n_clusters": n_clusters,
            "n_noise": int((labels < 0).sum()),
            "silhouette": round(sil, 4),
        },
    }


def run_birch() -> dict[str, Any]:
    x = StandardScaler().fit_transform(blobs())
    labels = Birch(n_clusters=3).fit_predict(x)
    return {
        "task": "clustering",
        "metrics": {
            "silhouette": round(float(silhouette_score(x, labels)), 4),
            "ari_vs_blobs": round(float(adjusted_rand_score(_blob_labels(), labels)), 4),
        },
    }
