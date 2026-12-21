"""Survival analysis demos. Owned by the my_ml package."""

from __future__ import annotations

from typing import Any

import numpy as np
from statsmodels.duration.hazard_regression import PHReg
from statsmodels.duration.survfunc import SurvfuncRight

from myml.demo_data import survival_table


def run_kaplan_meier() -> dict[str, Any]:
    frame = survival_table()
    surv = SurvfuncRight(frame["time"], frame["event"])
    median = float(surv.quantile(0.5)) if hasattr(surv, "quantile") else float("nan")
    if np.isnan(median):
        below = np.where(surv.surv_prob <= 0.5)[0]
        median = float(surv.surv_times[below[0]]) if len(below) else float(frame["time"].max())
    return {
        "task": "survival",
        "metrics": {
            "median_time": round(median, 4),
            "n_events": int(frame["event"].sum()),
        },
    }


def run_cox_ph() -> dict[str, Any]:
    frame = survival_table()
    model = PHReg(frame["time"], frame[["age", "risk"]], status=frame["event"]).fit()
    return {
        "task": "survival",
        "metrics": {
            "coef_age": round(float(model.params[0]), 4),
            "coef_risk": round(float(model.params[1]), 4),
        },
    }
