"""Classical forecasting demos. Owned by the my_ml package."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.forecasting.theta import ThetaModel
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from myml.demo_data import series_intermittent, series_seasonal


def _mae(y_true, y_pred) -> dict[str, float]:
    return {"mae": round(float(mean_absolute_error(y_true, y_pred)), 4)}


def run_seasonal_naive() -> dict[str, Any]:
    y = series_seasonal()
    train, test = y[:-12], y[-12:]
    pred = train[-12:]
    return {"task": "forecast", "metrics": _mae(test, pred)}


def run_holt_winters() -> dict[str, Any]:
    y = series_seasonal()
    train, test = y[:-12], y[-12:]
    model = ExponentialSmoothing(
        train, trend="add", seasonal="add", seasonal_periods=12
    ).fit()
    pred = model.forecast(len(test))
    return {"task": "forecast", "metrics": _mae(test, pred)}


def run_arima() -> dict[str, Any]:
    y = series_seasonal()
    train, test = y[:-12], y[-12:]
    model = ARIMA(train, order=(2, 1, 1), seasonal_order=(1, 0, 1, 12)).fit()
    pred = model.forecast(len(test))
    return {"task": "forecast", "metrics": _mae(test, pred)}


def run_theta() -> dict[str, Any]:
    y = series_seasonal()
    train, test = y[:-12], y[-12:]
    model = ThetaModel(train, period=12).fit()
    pred = np.asarray(model.forecast(len(test)))
    return {"task": "forecast", "metrics": _mae(test, pred)}


def run_croston() -> dict[str, Any]:
    y = series_intermittent()
    train, test = y[:-12], y[-12:]
    demand = train[train > 0]
    intervals = np.diff(np.flatnonzero(train > 0), prepend=0)
    intervals = intervals[intervals > 0]
    z = float(demand.mean()) if len(demand) else 0.0
    p = float(intervals.mean()) if len(intervals) else 1.0
    rate = z / max(p, 1e-6)
    pred = np.full(len(test), rate)
    return {
        "task": "forecast",
        "metrics": _mae(test, pred),
        "notes": ["Croston demo uses a constant rate z/p on intermittent demand."],
    }


def run_lag_boosting() -> dict[str, Any]:
    y = series_seasonal()
    lags = 12
    rows = []
    target = []
    for i in range(lags, len(y)):
        rows.append(y[i - lags : i])
        target.append(y[i])
    x = np.asarray(rows)
    t = np.asarray(target)
    split = len(t) - 12
    model = HistGradientBoostingRegressor(max_depth=3, random_state=42)
    model.fit(x[:split], t[:split])
    pred = model.predict(x[split:])
    return {"task": "forecast", "metrics": _mae(t[split:], pred)}


def run_kalman() -> dict[str, Any]:
    y = series_seasonal()
    train, test = y[:-12], y[-12:]
    level = float(train[0])
    trend = float(train[1] - train[0])
    p_level, p_trend = 1.0, 1.0
    q_level, q_trend, r = 0.05, 0.01, 0.8
    for value in train:
        level = level + trend
        p_level += p_trend + q_level
        p_trend += q_trend
        k_level = p_level / (p_level + r)
        k_trend = p_trend / (p_level + r)
        innov = value - level
        level += k_level * innov
        trend += k_trend * innov
        p_level *= 1 - k_level
        p_trend *= 1 - k_trend
    pred = np.array([level + trend * (step + 1) for step in range(len(test))])
    return {"task": "forecast", "metrics": _mae(test, pred)}


def run_hmm() -> dict[str, Any]:
    y = series_seasonal()
    obs = (y > np.median(y)).astype(int)
    # Two hidden regimes, discrete emissions. Demo counts Viterbi switches.
    start = np.array([0.5, 0.5])
    trans = np.array([[0.92, 0.08], [0.10, 0.90]])
    emit = np.array([[0.85, 0.15], [0.20, 0.80]])
    n = len(obs)
    dp = np.zeros((n, 2))
    ptr = np.zeros((n, 2), dtype=int)
    dp[0] = np.log(start + 1e-12) + np.log(emit[:, obs[0]] + 1e-12)
    for t in range(1, n):
        for state in range(2):
            scores = dp[t - 1] + np.log(trans[:, state] + 1e-12)
            ptr[t, state] = int(np.argmax(scores))
            dp[t, state] = scores[ptr[t, state]] + np.log(emit[state, obs[t]] + 1e-12)
    states = np.zeros(n, dtype=int)
    states[-1] = int(np.argmax(dp[-1]))
    for t in range(n - 2, -1, -1):
        states[t] = ptr[t + 1, states[t + 1]]
    switches = int(np.sum(states[1:] != states[:-1]))
    return {
        "task": "regimes",
        "metrics": {"n_switches": switches, "share_state1": round(float(states.mean()), 4)},
    }
