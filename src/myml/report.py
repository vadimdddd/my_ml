"""Write demo metrics and a short text report. Owned by the my_ml package."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def write_report(run_dir: Path, payload: dict[str, Any]) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = run_dir / "metrics.json"
    metrics_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    lines = [f"method: {payload.get('method')}", f"task: {payload.get('task')}"]
    metrics = payload.get("metrics") or {}
    for key, value in metrics.items():
        lines.append(f"{key}: {value}")
    notes = payload.get("notes") or []
    for note in notes:
        lines.append(f"note: {note}")
    (run_dir / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return metrics_path
