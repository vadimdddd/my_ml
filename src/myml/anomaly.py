"""Classical anomaly detection demos. Owned by the my_ml package."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.covariance import EllipticEnvelope
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

from myml.demo_data import anomaly_table, series_seasonal


def _labels(n: int = 400, n_out: int = 20) -> np.ndarray:
    y = np.zeros(n, dtype=int)
    y[-n_out:] = 1
    return y


def _score_metrics(y_true, scores) -> dict[str, float]:
    return {
        "roc_auc": round(float(roc_auc_score(y_true, scores)), 4),
        "pr_auc": round(float(average_precision_score(y_true, scores)), 4),
    }


def run_isolation_forest() -> dict[str, Any]:
    x = StandardScaler().fit_transform(anomaly_table())
    y = _labels()
    model = IsolationForest(random_state=42, contamination=0.05)
    model.fit(x)
    scores = -model.score_samples(x)
    return {"task": "anomaly", "metrics": _score_metrics(y, scores)}


def run_one_class_svm() -> dict[str, Any]:
    x = StandardScaler().fit_transform(anomaly_table())
    y = _labels()
    model = OneClassSVM(kernel="rbf", gamma="scale", nu=0.05)
    model.fit(x[y == 0])
    scores = -model.score_samples(x)
    return {"task": "anomaly", "metrics": _score_metrics(y, scores)}


def run_local_outlier_factor() -> dict[str, Any]:
    x = StandardScaler().fit_transform(anomaly_table())
    y = _labels()
    model = LocalOutlierFactor(n_neighbors=20, contamination=0.05)
    model.fit(x)
    scores = -model.negative_outlier_factor_
    return {"task": "anomaly", "metrics": _score_metrics(y, scores)}


def run_elliptic_envelope() -> dict[str, Any]:
    x = StandardScaler().fit_transform(anomaly_table())
    y = _labels()
    model = EllipticEnvelope(contamination=0.05, random_state=42)
    model.fit(x[y == 0])
    scores = -model.score_samples(x)
    return {"task": "anomaly", "metrics": _score_metrics(y, scores)}


def run_pca_residual() -> dict[str, Any]:
    x = StandardScaler().fit_transform(anomaly_table())
    y = _labels()
    pca = PCA(n_components=2, random_state=42)
    pca.fit(x[y == 0])
    recon = pca.inverse_transform(pca.transform(x))
    scores = np.mean((x - recon) ** 2, axis=1)
    return {"task": "anomaly", "metrics": _score_metrics(y, scores)}


def run_ewma_chart() -> dict[str, Any]:
    y = series_seasonal()
    baseline = y[:60]
    mu = float(baseline.mean())
    sigma = float(baseline.std() + 1e-6)
    ewma = mu
    scores = []
    lam = 0.2
    for value in y:
        ewma = lam * value + (1 - lam) * ewma
        scores.append(abs(ewma - mu) / sigma)
    labels = np.zeros(len(y), dtype=int)
    labels[-12:] = (np.abs(y[-12:] - mu) > 2.5 * sigma).astype(int)
    if labels.sum() == 0:
        labels[-1] = 1
    return {
        "task": "anomaly",
        "metrics": _score_metrics(labels, np.asarray(scores)),
        "notes": ["EWMA demo flags late points against the first-half baseline."],
    }
