"""Repository paths for my_ml. Owned by the my_ml package."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CATALOG_PATH = ROOT / "catalog" / "methods.json"
RUNS_DIR = ROOT / "runs"
