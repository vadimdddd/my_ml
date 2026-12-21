"""Rank catalog methods for a free-text task description.

Why this file exists: give the agent a first shortlist before reading cards.
Owned by the my_ml repository.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / "catalog" / "methods.json"

KEYWORDS = {
    "logistic_regression": ["класс", "отток", "вероятност", "baseline", "таблиц", "логист"],
    "linear_regression": ["регресс", "число", "цена", "линейн"],
    "ridge": ["ridge", "корреляц", "мультиколлин"],
    "lasso": ["lasso", "отбор признак"],
    "elastic_net": ["elastic"],
    "knn": ["сосед", "похож объект"],
    "svm": ["svm", "опорн"],
    "naive_bayes": ["байес", "быстрый baseline"],
    "decision_tree": ["правил", "дерево", "если-то"],
    "random_forest": ["лес", "random forest"],
    "extra_trees": ["extra trees"],
    "hist_gradient_boosting": ["histgradient", "sklearn бустинг"],
    "xgboost": ["xgboost", "бустинг", "таблиц", "точност"],
    "lightgbm": ["lightgbm", "большая таблиц"],
    "catboost": ["catboost", "категор"],
    "gaussian_process": ["неопределен", "мало строк", "эксперимент"],
    "seasonal_naive": ["сезон", "baseline прогноз"],
    "holt_winters": ["хольт", "тренд", "сезон"],
    "arima": ["arima", "sarima"],
    "theta": ["theta"],
    "croston": ["прерывист", "много нул", "спрос"],
    "lag_boosting": ["лаг", "календар"],
    "isolation_forest": ["аномал", "выброс", "брак таблиц"],
    "one_class_svm": ["только норма", "one-class"],
    "local_outlier_factor": ["lof", "локальн аномал"],
    "elliptic_envelope": ["эллипс", "гаусс"],
    "pca_residual": ["датчик", "спектр", "pca остат"],
    "ewma_chart": ["ewma", "процесс", "сдвиг средн"],
    "kmeans": ["кластер", "сегмент", "k-means", "kmeans"],
    "dbscan": ["dbscan", "шум", "произвольн форм"],
    "agglomerative": ["дендрограмм", "иерарх"],
    "gaussian_mixture": ["смесь гаусс", "мягк кластер"],
    "birch": ["birch", "большая выборк кластер"],
    "tfidf_linear": ["текст", "класс документ", "заявк", "tf-idf"],
    "char_ngram": ["опечат", "артикул", "символ"],
    "bm25": ["поиск", "найти документ", "bm25"],
    "lda": ["тем", "lda"],
    "nmf_topics": ["nmf тем"],
    "template_match": ["шаблон", "эталон детал"],
    "hog_svm": ["hog", "простой класс кадр"],
    "orb_match": ["orb", "совмест", "выровн"],
    "color_hist": ["цвет", "гистограмм"],
    "mog2": ["фон", "движен", "камер"],
    "watershed": ["watershed", "слипш"],
    "grabcut": ["grabcut", "рамк", "маск"],
    "popularity": ["рекоменд", "холодн", "популярн"],
    "item_knn": ["рекоменд", "похож товар"],
    "content_tfidf": ["описан товар", "контентн рекоменд"],
    "pca": ["pca", "снизить размер", "сжать признак"],
    "svd_lsa": ["lsa", "svd текст"],
    "nmf": ["nmf", "спектр неотриц"],
    "tsne": ["tsne", "визуализ"],
    "kaplan_meier": ["дожит", "каплан", "надежност", "цензур"],
    "cox_ph": ["кокс", "cox", "риск", "время до события"],
}

NEURAL_HINTS = [
    "нейросет",
    "yolo",
    "детектор объект",
    "ocr",
    "vlm",
    "вопрос по кадру",
    "сегментац фото",
    "произвольн объект",
]


def tokenize(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower())


def score_method(method: dict, query: str) -> int:
    blob = " ".join(
        [
            method["id"],
            method["title"],
            method["when"],
            method["why"],
            " ".join(method["tasks"]),
            " ".join(method["input_types"]),
        ]
    ).lower()
    score = 0
    for token in re.findall(r"[a-zA-Zа-яА-Я0-9_+-]{3,}", query):
        if token in blob:
            score += 2
    for key in KEYWORDS.get(method["id"], []):
        if key in query:
            score += 5
    return score


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("query", nargs="+")
    parser.add_argument("--top", type=int, default=5)
    args = parser.parse_args()
    query = tokenize(" ".join(args.query))
    catalog = json.loads(CATALOG.read_text(encoding="utf-8"))
    ranked = []
    for method in catalog["methods"]:
        ranked.append((score_method(method, query), method))
    ranked.sort(key=lambda item: (-item[0], item[1]["id"]))
    print(f"query: {query}")
    if any(hint in query for hint in NEURAL_HINTS):
        print("hint: возможно, классики мало; смотри my_containers")
    shown = 0
    for score, method in ranked:
        if score <= 0:
            continue
        print(f"{score:3d}  {method['family']}/{method['id']}: {method['when']}")
        shown += 1
        if shown >= args.top:
            break
    if shown == 0:
        print("нет уверенного совпадения, открой README: Какой метод брать")
        raise SystemExit(2)


if __name__ == "__main__":
    main()
