"""Rank catalog methods for a free-text task description.

Why this file exists: give the agent a first shortlist using input type,
labels, volume and a neural-network ban, not only keywords.
Owned by the my_ml repository.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / "catalog" / "methods.json"

KEYWORDS = {
    "logistic_regression": ["класс", "отток", "вероятност", "baseline", "логист"],
    "linear_regression": ["регресс", "цена", "линейн"],
    "ridge": ["ridge", "корреляц", "мультиколлин"],
    "lasso": ["lasso", "отбор признак"],
    "elastic_net": ["elastic"],
    "knn": ["сосед"],
    "svm": ["svm", "опорн"],
    "naive_bayes": ["байес"],
    "decision_tree": ["правил", "дерево", "если-то"],
    "random_forest": ["лес", "random forest"],
    "extra_trees": ["extra trees"],
    "hist_gradient_boosting": ["histgradient"],
    "xgboost": ["xgboost", "бустинг", "точност"],
    "lightgbm": ["lightgbm"],
    "catboost": ["catboost", "категор"],
    "gaussian_process": ["неопределен", "мало строк"],
    "balanced_boosting": ["дисбаланс", "редкий класс", "полнота"],
    "calibrated_proba": ["калибр", "порог вероят"],
    "seasonal_naive": ["сезон"],
    "holt_winters": ["хольт", "тренд"],
    "arima": ["arima", "sarima"],
    "theta": ["theta"],
    "croston": ["прерывист", "много нул", "спрос"],
    "lag_boosting": ["лаг", "календар"],
    "kalman": ["калман", "датчик шум"],
    "hmm": ["режим", "скрыт", "hmm", "марков"],
    "isolation_forest": ["аномал", "выброс"],
    "one_class_svm": ["только норма", "one-class"],
    "local_outlier_factor": ["lof", "локальн аномал"],
    "elliptic_envelope": ["эллипс"],
    "pca_residual": ["спектр", "pca остат"],
    "ewma_chart": ["ewma", "сдвиг средн"],
    "kmeans": ["кластер", "сегмент", "k-means", "kmeans"],
    "dbscan": ["dbscan", "произвольн форм"],
    "hdbscan": ["hdbscan", "разная плотн"],
    "agglomerative": ["дендрограмм", "иерарх"],
    "gaussian_mixture": ["смесь гаусс", "мягк кластер"],
    "birch": ["birch"],
    "tfidf_linear": ["класс документ", "заявк", "tf-idf"],
    "char_ngram": ["опечат", "артикул"],
    "bm25": ["поиск", "найти документ", "bm25"],
    "lda": ["тем", "lda"],
    "nmf_topics": ["nmf тем"],
    "template_match": ["шаблон", "эталон"],
    "hog_svm": ["hog"],
    "orb_match": ["orb", "выровн"],
    "color_hist": ["цвет", "гистограмм"],
    "mog2": ["фон", "движен"],
    "watershed": ["watershed", "слипш"],
    "grabcut": ["grabcut", "рамк"],
    "popularity": ["холодн", "популярн"],
    "item_knn": ["похож товар"],
    "content_tfidf": ["описан товар"],
    "als": ["als", "матричн разлож", "неявн"],
    "apriori": ["корзин", "совместн покуп", "ассоциац", "apriori"],
    "pca": ["pca", "снизить размер", "сжать признак"],
    "svd_lsa": ["lsa", "svd текст"],
    "nmf": ["nmf"],
    "tsne": ["tsne", "визуализ"],
    "kaplan_meier": ["дожит", "каплан", "надежност", "цензур"],
    "cox_ph": ["кокс", "cox", "время до события"],
}

INPUT_HINTS = {
    "table": ["таблиц", "csv", "признак", "клиент", "отток", "колонк"],
    "series": ["ряд", "прогноз", "спрос", "продаж по дням", "временн"],
    "text": ["текст", "документ", "заявк", "письм", "отзыв"],
    "image": ["кадр", "фото", "изображен", "детал", "камер"],
    "video": ["видео", "ролик"],
    "events": ["рекоменд", "корзин", "покупк", "клик"],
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
    "современн детект",
]


def tokenize(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower())


def detect_inputs(query: str) -> set[str]:
    found = set()
    for name, hints in INPUT_HINTS.items():
        if any(hint in query for hint in hints):
            found.add(name)
    return found


def score_method(method: dict, query: str, inputs: set[str]) -> int:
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
            score += 6
    method_inputs = set(method["input_types"])
    if inputs:
        if method_inputs & inputs:
            score += 8
        else:
            score -= 6
    if "без размет" in query or "нет размет" in query or "без меток" in query:
        score += 5 if not method["needs_labels"] else -4
    if "мало строк" in query or "мало данных" in query:
        if method["min_samples"] <= 50:
            score += 3
        if method["id"] in {"lightgbm", "birch"}:
            score -= 3
    if "дисбаланс" in query or "редкий класс" in query:
        if method["id"] in {"balanced_boosting", "logistic_regression"}:
            score += 6
    if "вероятност" in query and method["id"] == "calibrated_proba":
        score += 5
    if method["id"] in {"logistic_regression", "seasonal_naive", "popularity"}:
        score += 1
    return score


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("query", nargs="+")
    parser.add_argument("--top", type=int, default=5)
    args = parser.parse_args()
    query = tokenize(" ".join(args.query))
    catalog = json.loads(CATALOG.read_text(encoding="utf-8"))
    inputs = detect_inputs(query)
    ranked = []
    for method in catalog["methods"]:
        ranked.append((score_method(method, query, inputs), method))
    ranked.sort(key=lambda item: (-item[0], item[1]["id"]))
    print(f"query: {query}")
    if inputs:
        print("inputs: " + ", ".join(sorted(inputs)))
    if any(hint in query for hint in NEURAL_HINTS):
        print("hint: классики может не хватить; смотри my_containers")
        print("why: сырое фото, OCR, вопрос по кадру или современная детекция закрываются нейросетями")
    shown = 0
    for score, method in ranked:
        if score <= 0:
            continue
        labels = "labels" if method["needs_labels"] else "no-labels"
        print(
            f"{score:3d}  {method['family']}/{method['id']} [{labels}]: {method['when']}"
        )
        shown += 1
        if shown >= args.top:
            break
    if shown == 0:
        print("нет уверенного совпадения, открой README: Какой метод брать")
        raise SystemExit(2)


if __name__ == "__main__":
    main()
