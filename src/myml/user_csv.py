"""Train a tabular method on a user CSV. Owned by the my_ml package."""

from __future__ import annotations

from typing import Any

import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import (
    ElasticNet,
    Lasso,
    LinearRegression,
    LogisticRegression,
    Ridge,
)
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from myml.tabular import _encode

TABULAR_CSV = {
    "logistic_regression",
    "linear_regression",
    "ridge",
    "lasso",
    "elastic_net",
    "knn",
    "svm",
    "naive_bayes",
    "decision_tree",
    "random_forest",
    "extra_trees",
    "hist_gradient_boosting",
    "xgboost",
    "lightgbm",
    "catboost",
    "balanced_boosting",
    "calibrated_proba",
}


def _is_classification(y: pd.Series) -> bool:
    if not pd.api.types.is_numeric_dtype(y):
        return True
    return y.nunique(dropna=True) <= 12


def _estimator(method_id: str, classification: bool):
    if method_id == "logistic_regression":
        return LogisticRegression(max_iter=400, class_weight="balanced")
    if method_id == "linear_regression":
        return LinearRegression()
    if method_id == "ridge":
        return Ridge(alpha=1.0)
    if method_id == "lasso":
        return Lasso(alpha=0.05, max_iter=4000)
    if method_id == "elastic_net":
        return ElasticNet(alpha=0.05, l1_ratio=0.5, max_iter=4000)
    if method_id == "knn":
        return KNeighborsClassifier(n_neighbors=7) if classification else KNeighborsRegressor()
    if method_id == "svm":
        return SVC(kernel="rbf", probability=True) if classification else SVR()
    if method_id == "naive_bayes":
        return GaussianNB()
    if method_id == "decision_tree":
        return (
            DecisionTreeClassifier(max_depth=4, class_weight="balanced")
            if classification
            else DecisionTreeRegressor(max_depth=4, random_state=42)
        )
    if method_id == "random_forest":
        return (
            RandomForestClassifier(n_estimators=120, class_weight="balanced", random_state=42)
            if classification
            else RandomForestRegressor(n_estimators=120, random_state=42)
        )
    if method_id == "extra_trees":
        return (
            ExtraTreesClassifier(n_estimators=160, class_weight="balanced", random_state=42)
            if classification
            else ExtraTreesRegressor(n_estimators=160, random_state=42)
        )
    if method_id == "hist_gradient_boosting":
        return (
            HistGradientBoostingClassifier(max_depth=4, random_state=42)
            if classification
            else HistGradientBoostingRegressor(max_depth=4, random_state=42)
        )
    if method_id == "xgboost":
        if classification:
            from xgboost import XGBClassifier

            return XGBClassifier(
                n_estimators=120, max_depth=4, learning_rate=0.08, eval_metric="logloss", random_state=42
            )
        from xgboost import XGBRegressor

        return XGBRegressor(n_estimators=120, max_depth=4, learning_rate=0.08, random_state=42)
    if method_id in {"lightgbm", "balanced_boosting"}:
        if classification:
            from lightgbm import LGBMClassifier

            weight = "balanced" if method_id == "balanced_boosting" else None
            return LGBMClassifier(
                n_estimators=140,
                max_depth=4,
                learning_rate=0.08,
                class_weight=weight,
                random_state=42,
                verbosity=-1,
            )
        from lightgbm import LGBMRegressor

        return LGBMRegressor(n_estimators=140, max_depth=4, learning_rate=0.08, random_state=42, verbosity=-1)
    if method_id == "catboost":
        if classification:
            from catboost import CatBoostClassifier

            return CatBoostClassifier(
                iterations=120, depth=4, learning_rate=0.08, verbose=False, random_seed=42, allow_writing_files=False
            )
        from catboost import CatBoostRegressor

        return CatBoostRegressor(
            iterations=120, depth=4, learning_rate=0.08, verbose=False, random_seed=42, allow_writing_files=False
        )
    if method_id == "calibrated_proba":
        return LogisticRegression(max_iter=400, class_weight="balanced")
    raise KeyError(method_id)


def run_csv(method_id: str, csv_path: str, target: str) -> dict[str, Any]:
    if method_id not in TABULAR_CSV:
        raise ValueError(
            f"{method_id} пока не принимает CSV. Для своего файла бери табличный метод из my_tabular."
        )
    frame = pd.read_csv(csv_path)
    if target not in frame.columns:
        raise ValueError(f"нет столбца цели {target}")
    y = frame[target]
    x = frame.drop(columns=[target])
    classification = _is_classification(y)
    if method_id in {"linear_regression", "ridge", "lasso", "elastic_net"}:
        classification = False
    if method_id in {"logistic_regression", "calibrated_proba", "naive_bayes", "balanced_boosting"}:
        classification = True
    stratify = y if classification and y.nunique() > 1 else None
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.25, random_state=42, stratify=stratify
    )
    estimator = _estimator(method_id, classification)
    if method_id == "catboost":
        cat_idx = [
            i for i, c in enumerate(x_train.columns) if not pd.api.types.is_numeric_dtype(x_train[c])
        ]
        estimator.fit(x_train, y_train, cat_features=cat_idx)
        pred = estimator.predict(x_test)
        if classification:
            proba = estimator.predict_proba(x_test)
            score = proba[:, 1] if proba.shape[1] == 2 else None
            metrics = {
                "accuracy": round(float(accuracy_score(y_test, pred)), 4),
                "f1": round(float(f1_score(y_test, pred, average="binary" if y.nunique() == 2 else "macro")), 4),
            }
            if score is not None:
                metrics["roc_auc"] = round(float(roc_auc_score(y_test, score)), 4)
            return {"task": "classification", "metrics": metrics, "notes": [f"csv={csv_path}", f"target={target}"]}
        return {
            "task": "regression",
            "metrics": {
                "mae": round(float(mean_absolute_error(y_test, pred)), 4),
                "r2": round(float(r2_score(y_test, pred)), 4),
            },
            "notes": [f"csv={csv_path}", f"target={target}"],
        }
    pipe = Pipeline([("prep", _encode(x_train)), ("model", estimator)])
    if method_id == "calibrated_proba":
        model = CalibratedClassifierCV(pipe, method="isotonic", cv=3)
        model.fit(x_train, y_train)
        pred = model.predict(x_test)
        proba = model.predict_proba(x_test)
    else:
        pipe.fit(x_train, y_train)
        pred = pipe.predict(x_test)
        proba = pipe.predict_proba(x_test) if classification and hasattr(pipe, "predict_proba") else None
    if classification:
        metrics = {
            "accuracy": round(float(accuracy_score(y_test, pred)), 4),
            "f1": round(float(f1_score(y_test, pred, average="binary" if y.nunique() == 2 else "macro")), 4),
        }
        if proba is not None and y.nunique() == 2:
            metrics["roc_auc"] = round(float(roc_auc_score(y_test, proba[:, 1])), 4)
        return {"task": "classification", "metrics": metrics, "notes": [f"csv={csv_path}", f"target={target}"]}
    return {
        "task": "regression",
        "metrics": {
            "mae": round(float(mean_absolute_error(y_test, pred)), 4),
            "r2": round(float(r2_score(y_test, pred)), 4),
        },
        "notes": [f"csv={csv_path}", f"target={target}"],
    }
