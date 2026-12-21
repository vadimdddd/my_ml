"""Run one classical ML demo and write metrics under runs/.

Owned by the my_ml repository. Usage:
  python scripts/run_method.py --method xgboost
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


def run_one(method_id: str) -> Path:
    payload = get_method(method_id)()
    payload["method"] = method_id
    return write_report(RUNS_DIR / method_id, payload)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method")
    parser.add_argument("--all", action="store_true")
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
    path = run_one(args.method)
    print(path)


if __name__ == "__main__":
    main()
