"""Catalog and suggestion checks. Owned by my_ml tests."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_catalog_has_54_methods() -> None:
    data = json.loads((ROOT / "catalog" / "methods.json").read_text(encoding="utf-8"))
    assert len(data["methods"]) == 54
    ids = [item["id"] for item in data["methods"]]
    assert len(ids) == len(set(ids))


def test_suggest_tabular_churn() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "suggest.py"),
            "нужно предсказать отток клиентов по таблице",
        ],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert proc.returncode == 0, proc.stderr
    assert "logistic_regression" in proc.stdout or "xgboost" in proc.stdout


def test_run_logistic_demo() -> None:
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "run_method.py"), "--method", "logistic_regression"],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert proc.returncode == 0, proc.stderr
    metrics = ROOT / "runs" / "logistic_regression" / "metrics.json"
    assert metrics.is_file()
