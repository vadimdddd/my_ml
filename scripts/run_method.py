"""Run one classical ML demo or a tabular method on a user CSV.

Owned by the my_ml repository. Usage:
  python scripts/run_method.py --method xgboost
  python scripts/run_method.py --method xgboost --csv data/sample_table.csv --target target
  python scripts/run_method.py --all
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from myml.paths import RUNS_DIR
from myml.registry import METHODS, get_method
from myml.report import write_report
from myml.user_csv import run_csv


def run_one(method_id: str, csv_path: str | None = None, target: str | None = None) -> Path:
    if csv_path:
        if not target:
            raise SystemExit("for --csv specify --target")
        payload = run_csv(method_id, csv_path, target)
    else:
        payload = get_method(method_id)()
    payload["method"] = method_id
    suffix = method_id if not csv_path else f"{method_id}_csv"
    return write_report(RUNS_DIR / suffix, payload)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--csv")
    parser.add_argument("--target")
    args = parser.parse_args()
    if args.all:
        failed = []
        for method_id in METHODS:
            try:
                path = run_one(method_id)
                print(f"OK {method_id} -> {path}")
            except Exception as exc:  # noqa: BLE001
                failed.append((method_id, str(exc)))
                print(f"FAIL {method_id}: {exc}", file=sys.stderr)
        if failed:
            raise SystemExit(1)
        return
    if not args.method:
        raise SystemExit("need --method or --all")
    path = run_one(args.method, args.csv, args.target)
    print(path)


if __name__ == "__main__":
    main()
