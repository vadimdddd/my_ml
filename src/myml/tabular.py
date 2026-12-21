"""Tabular classical models for demos. Owned by the my_ml package."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.gaussian_process import GaussianProcessClassifier, GaussianProcessRegressor
from sklearn.linear_model import (
    ElasticNet,
    Lasso,
    LinearRegression,
    LogisticRegression,
    Ridge,
)
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    f1_score,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from myml.demo_data import tabular_classification, tabular_regression


def _cat_num(frame: pd.DataFrame) -> tuple[list[str], list[str]]:
    cat = [
        c
        for c in frame.columns
        if not pd.api.types.is_numeric_dtype(frame[c])
    ]
    num = [c for c in frame.columns if c not in cat]
    return cat, num


def _encode(frame: pd.DataFrame) -> ColumnTransformer:
    cat, num = _cat_num(frame)
    transformers = []
    if num:
        transformers.append(("num", StandardScaler(), num))
    if cat:
        transformers.append(("cat", OneHotEncoder(handle_unknown="ignore"), cat))
    return ColumnTransformer(transformers)


def _split_cls():
    x, y = tabular_classification()
    return train_test_split(x, y, test_size=0.25, random_state=42, stratify=y)


def _split_reg():
    x, y = tabular_regression()
    return train_test_split(x, y, test_size=0.25, random_state=42)


def _cls_metrics(y_true, proba, pred) -> dict[str, float]:
    out = {
        "accuracy": round(float(accuracy_score(y_true, pred)), 4),
        "f1": round(float(f1_score(y_true, pred)), 4),
    }
    if proba is not None:
        out["roc_auc"] = round(float(roc_auc_score(y_true, proba)), 4)
    return out


def _reg_metrics(y_true, pred) -> dict[str, float]:
    return {
        "mae": round(float(mean_absolute_error(y_true, pred)), 4),
        "r2": round(float(r2_score(y_true, pred)), 4),
    }


def _fit_cls(estimator, scale: bool = True) -> dict[str, Any]:
    x_train, x_test, y_train, y_test = _split_cls()
    steps = [("prep", _encode(x_train))]
    if not scale:
        cat, num = _cat_num(x_train)
        transformers = []
        if num:
            transformers.append(("num", "passthrough", num))
        if cat:
            transformers.append(("cat", OneHotEncoder(handle_unknown="ignore"), cat))
        steps = [("prep", ColumnTransformer(transformers))]
    pipe = Pipeline(steps + [("model", estimator)])
    pipe.fit(x_train, y_train)
    pred = pipe.predict(x_test)
    proba = pipe.predict_proba(x_test)[:, 1] if hasattr(pipe, "predict_proba") else None
    return {"task": "classification", "metrics": _cls_metrics(y_test, proba, pred)}


def _fit_reg(estimator) -> dict[str, Any]:
    x_train, x_test, y_train, y_test = _split_reg()
    pipe = Pipeline([("prep", _encode(x_train)), ("model", estimator)])
    pipe.fit(x_train, y_train)
    pred = pipe.predict(x_test)
    return {"task": "regression", "metrics": _reg_metrics(y_test, pred)}


def run_logistic_regression() -> dict[str, Any]:
    return _fit_cls(LogisticRegression(max_iter=400, class_weight="balanced"))


def run_linear_regression() -> dict[str, Any]:
    return _fit_reg(LinearRegression())


def run_ridge() -> dict[str, Any]:
    return _fit_reg(Ridge(alpha=1.0))


def run_lasso() -> dict[str, Any]:
    return _fit_reg(Lasso(alpha=0.05, max_iter=4000))


def run_elastic_net() -> dict[str, Any]:
    return _fit_reg(ElasticNet(alpha=0.05, l1_ratio=0.5, max_iter=4000))


def run_knn() -> dict[str, Any]:
    cls = _fit_cls(KNeighborsClassifier(n_neighbors=7))
    return cls


def run_svm() -> dict[str, Any]:
    return _fit_cls(SVC(kernel="rbf", probability=True, class_weight="balanced"))


def run_naive_bayes() -> dict[str, Any]:
    return _fit_cls(GaussianNB())


def run_decision_tree() -> dict[str, Any]:
    return _fit_cls(DecisionTreeClassifier(max_depth=4, class_weight="balanced"), scale=False)


def run_random_forest() -> dict[str, Any]:
    return _fit_cls(
        RandomForestClassifier(
            n_estimators=120, max_depth=8, class_weight="balanced", random_state=42
        ),
        scale=False,
    )


def run_extra_trees() -> dict[str, Any]:
    return _fit_cls(
        ExtraTreesClassifier(
            n_estimators=160, max_depth=8, class_weight="balanced", random_state=42
        ),
        scale=False,
    )


def run_hist_gradient_boosting() -> dict[str, Any]:
    return _fit_cls(
        HistGradientBoostingClassifier(max_depth=4, learning_rate=0.08, random_state=42),
        scale=False,
    )


def run_xgboost() -> dict[str, Any]:
    from xgboost import XGBClassifier

    return _fit_cls(
        XGBClassifier(
            n_estimators=120,
            max_depth=4,
            learning_rate=0.08,
            subsample=0.9,
            eval_metric="logloss",
            random_state=42,
        ),
        scale=False,
    )


def run_lightgbm() -> dict[str, Any]:
    from lightgbm import LGBMClassifier

    return _fit_cls(
        LGBMClassifier(
            n_estimators=140,
            max_depth=4,
            learning_rate=0.08,
            subsample=0.9,
            random_state=42,
            verbosity=-1,
        ),
        scale=False,
    )


def run_catboost() -> dict[str, Any]:
    from catboost import CatBoostClassifier

    x_train, x_test, y_train, y_test = _split_cls()
    cat_idx = [
        i
        for i, c in enumerate(x_train.columns)
        if not pd.api.types.is_numeric_dtype(x_train[c])
    ]
    model = CatBoostClassifier(
        iterations=120,
        depth=4,
        learning_rate=0.08,
        verbose=False,
        random_seed=42,
        allow_writing_files=False,
    )
    model.fit(x_train, y_train, cat_features=cat_idx)
    proba = model.predict_proba(x_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    return {"task": "classification", "metrics": _cls_metrics(y_test, proba, pred)}


def run_balanced_boosting() -> dict[str, Any]:
    from lightgbm import LGBMClassifier

    return _fit_cls(
        LGBMClassifier(
            n_estimators=140,
            max_depth=4,
            learning_rate=0.08,
            class_weight="balanced",
            random_state=42,
            verbosity=-1,
        ),
        scale=False,
    )


def run_calibrated_proba() -> dict[str, Any]:
    x_train, x_test, y_train, y_test = _split_cls()
    base = Pipeline(
        [
            ("prep", _encode(x_train)),
            ("model", LogisticRegression(max_iter=400, class_weight="balanced")),
        ]
    )
    model = CalibratedClassifierCV(base, method="isotonic", cv=3)
    model.fit(x_train, y_train)
    proba = model.predict_proba(x_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    metrics = _cls_metrics(y_test, proba, pred)
    metrics["brier"] = round(float(brier_score_loss(y_test, proba)), 4)
    return {"task": "classification", "metrics": metrics}


def run_gaussian_process() -> dict[str, Any]:
    x, y = tabular_classification(n=180)
    x_num = x.drop(columns=["city"])
    x_train, x_test, y_train, y_test = train_test_split(
        x_num, y, test_size=0.25, random_state=42, stratify=y
    )
    scaler = StandardScaler()
    x_train_s = scaler.fit_transform(x_train)
    x_test_s = scaler.transform(x_test)
    model = GaussianProcessClassifier(random_state=42)
    model.fit(x_train_s, y_train)
    proba = model.predict_proba(x_test_s)[:, 1]
    pred = model.predict(x_test_s)
    return {
        "task": "classification",
        "metrics": _cls_metrics(y_test, proba, pred),
        "notes": ["GP demo uses only numeric columns and a smaller sample."],
    }


REGRESSION_EXTRAS = {
    "random_forest": lambda: _fit_reg(
        RandomForestRegressor(n_estimators=120, random_state=42)
    ),
    "hist_gradient_boosting": lambda: _fit_reg(
        HistGradientBoostingRegressor(max_depth=4, random_state=42)
    ),
    "knn": lambda: _fit_reg(KNeighborsRegressor(n_neighbors=7)),
    "svm": lambda: _fit_reg(SVR(kernel="rbf")),
    "decision_tree": lambda: _fit_reg(DecisionTreeRegressor(max_depth=4, random_state=42)),
    "extra_trees": lambda: _fit_reg(ExtraTreesRegressor(n_estimators=160, random_state=42)),
    "gaussian_process": lambda: _fit_reg(GaussianProcessRegressor(random_state=42)),
}
