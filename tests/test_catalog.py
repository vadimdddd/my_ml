"""Catalog and suggestion checks. Owned by my_ml tests."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FAMILY_METHODS = [
    "logistic_regression",
    "seasonal_naive",
    "isolation_forest",
    "kmeans",
    "tfidf_linear",
    "template_match",
    "popularity",
    "pca",
    "kaplan_meier",
    "hdbscan",
    "als",
    "kalman",
]


def test_catalog_has_61_methods() -> None:
    data = json.loads((ROOT / "catalog" / "methods.json").read_text(encoding="utf-8"))
    assert len(data["methods"]) == 61
    ids = [item["id"] for item in data["methods"]]
    assert len(ids) == len(set(ids))


def test_suggest_tabular_churn() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "suggest.py"),
            "нужно предсказать отток клиентов по таблице, редкий класс, важна полнота",
        ],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert proc.returncode == 0, proc.stderr
    assert "balanced_boosting" in proc.stdout or "logistic_regression" in proc.stdout


def test_family_demos() -> None:
    for method_id in FAMILY_METHODS:
        proc = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "run_method.py"), "--method", method_id],
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        assert proc.returncode == 0, f"{method_id}: {proc.stderr}"
        metrics = ROOT / "runs" / method_id / "metrics.json"
        assert metrics.is_file()


def test_csv_xgboost() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "run_method.py"),
            "--method",
            "xgboost",
            "--csv",
            str(ROOT / "data" / "sample_table.csv"),
            "--target",
            "target",
        ],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert proc.returncode == 0, proc.stderr
    metrics = ROOT / "runs" / "xgboost_csv" / "metrics.json"
    assert metrics.is_file()
