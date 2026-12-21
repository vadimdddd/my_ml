"""Method id to demo runner. Owned by the my_ml package."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from myml import anomaly, clustering, cv_classical, dimred, nlp, recommend, survival
from myml import tabular, timeseries

Runner = Callable[[], dict[str, Any]]

METHODS: dict[str, Runner] = {
    "logistic_regression": tabular.run_logistic_regression,
    "linear_regression": tabular.run_linear_regression,
    "ridge": tabular.run_ridge,
    "lasso": tabular.run_lasso,
    "elastic_net": tabular.run_elastic_net,
    "knn": tabular.run_knn,
    "svm": tabular.run_svm,
    "naive_bayes": tabular.run_naive_bayes,
    "decision_tree": tabular.run_decision_tree,
    "random_forest": tabular.run_random_forest,
    "extra_trees": tabular.run_extra_trees,
    "hist_gradient_boosting": tabular.run_hist_gradient_boosting,
    "xgboost": tabular.run_xgboost,
    "lightgbm": tabular.run_lightgbm,
    "catboost": tabular.run_catboost,
    "gaussian_process": tabular.run_gaussian_process,
    "balanced_boosting": tabular.run_balanced_boosting,
    "calibrated_proba": tabular.run_calibrated_proba,
    "seasonal_naive": timeseries.run_seasonal_naive,
    "holt_winters": timeseries.run_holt_winters,
    "arima": timeseries.run_arima,
    "theta": timeseries.run_theta,
    "croston": timeseries.run_croston,
    "lag_boosting": timeseries.run_lag_boosting,
    "kalman": timeseries.run_kalman,
    "hmm": timeseries.run_hmm,
    "isolation_forest": anomaly.run_isolation_forest,
    "one_class_svm": anomaly.run_one_class_svm,
    "local_outlier_factor": anomaly.run_local_outlier_factor,
    "elliptic_envelope": anomaly.run_elliptic_envelope,
    "pca_residual": anomaly.run_pca_residual,
    "ewma_chart": anomaly.run_ewma_chart,
    "kmeans": clustering.run_kmeans,
    "dbscan": clustering.run_dbscan,
    "agglomerative": clustering.run_agglomerative,
    "gaussian_mixture": clustering.run_gaussian_mixture,
    "birch": clustering.run_birch,
    "hdbscan": clustering.run_hdbscan,
    "tfidf_linear": nlp.run_tfidf_linear,
    "bm25": nlp.run_bm25,
    "lda": nlp.run_lda,
    "nmf_topics": nlp.run_nmf_topics,
    "char_ngram": nlp.run_char_ngram,
    "template_match": cv_classical.run_template_match,
    "hog_svm": cv_classical.run_hog_svm,
    "orb_match": cv_classical.run_orb_match,
    "color_hist": cv_classical.run_color_hist,
    "mog2": cv_classical.run_mog2,
    "watershed": cv_classical.run_watershed,
    "grabcut": cv_classical.run_grabcut,
    "popularity": recommend.run_popularity,
    "item_knn": recommend.run_item_knn,
    "content_tfidf": recommend.run_content_tfidf,
    "als": recommend.run_als,
    "apriori": recommend.run_apriori,
    "pca": dimred.run_pca,
    "svd_lsa": dimred.run_svd_lsa,
    "nmf": dimred.run_nmf,
    "tsne": dimred.run_tsne,
    "kaplan_meier": survival.run_kaplan_meier,
    "cox_ph": survival.run_cox_ph,
}


def get_method(method_id: str) -> Runner:
    if method_id not in METHODS:
        known = ", ".join(sorted(METHODS))
        raise KeyError(f"unknown method {method_id}. Known: {known}")
    return METHODS[method_id]
