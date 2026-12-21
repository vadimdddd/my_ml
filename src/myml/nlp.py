"""Classical text methods. Owned by the my_ml package."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

import numpy as np
from sklearn.decomposition import NMF, LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from myml.demo_data import search_corpus, texts


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-zA-Zа-яА-Я0-9]+", text.lower())


def run_tfidf_linear() -> dict[str, Any]:
    docs, y = texts()
    x_train, x_test, y_train, y_test = train_test_split(
        docs, y, test_size=0.33, random_state=42, stratify=y
    )
    pipe = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1)),
            ("clf", LinearSVC(class_weight="balanced")),
        ]
    )
    pipe.fit(x_train, y_train)
    pred = pipe.predict(x_test)
    return {
        "task": "text_classification",
        "metrics": {
            "accuracy": round(float(accuracy_score(y_test, pred)), 4),
            "f1": round(float(f1_score(y_test, pred)), 4),
        },
    }


def run_char_ngram() -> dict[str, Any]:
    docs, y = texts()
    x_train, x_test, y_train, y_test = train_test_split(
        docs, y, test_size=0.33, random_state=42, stratify=y
    )
    pipe = Pipeline(
        [
            ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))),
            ("clf", LinearSVC(class_weight="balanced")),
        ]
    )
    pipe.fit(x_train, y_train)
    pred = pipe.predict(x_test)
    return {
        "task": "text_classification",
        "metrics": {
            "accuracy": round(float(accuracy_score(y_test, pred)), 4),
            "f1": round(float(f1_score(y_test, pred)), 4),
        },
    }


def run_bm25() -> dict[str, Any]:
    docs, query = search_corpus()
    tokenized = [_tokenize(doc) for doc in docs]
    q = _tokenize(query)
    df = Counter()
    for doc in tokenized:
        df.update(set(doc))
    n = len(docs)
    avgdl = float(np.mean([len(doc) for doc in tokenized]))
    k1, b = 1.5, 0.75
    scores = []
    for doc in tokenized:
        tf = Counter(doc)
        score = 0.0
        for term in q:
            if term not in tf:
                continue
            idf = math.log(1 + (n - df[term] + 0.5) / (df[term] + 0.5))
            denom = tf[term] + k1 * (1 - b + b * len(doc) / avgdl)
            score += idf * (tf[term] * (k1 + 1) / denom)
        scores.append(score)
    order = list(np.argsort(scores)[::-1])
    return {
        "task": "search",
        "metrics": {
            "top1_index": int(order[0]),
            "top1_score": round(float(scores[order[0]]), 4),
        },
        "notes": [f"query={query}", f"top_doc={docs[order[0]]}"],
    }


def run_lda() -> dict[str, Any]:
    docs, _ = texts()
    vec = CountVectorizer(min_df=1)
    x = vec.fit_transform(docs)
    lda = LatentDirichletAllocation(n_components=2, random_state=42)
    lda.fit(x)
    topic_mass = lda.transform(x).mean(axis=0)
    return {
        "task": "topics",
        "metrics": {
            "topic0_mass": round(float(topic_mass[0]), 4),
            "topic1_mass": round(float(topic_mass[1]), 4),
        },
    }


def run_nmf_topics() -> dict[str, Any]:
    docs, _ = texts()
    vec = TfidfVectorizer(min_df=1)
    x = vec.fit_transform(docs)
    nmf = NMF(n_components=2, random_state=42, max_iter=400)
    w = nmf.fit_transform(x)
    return {
        "task": "topics",
        "metrics": {
            "recon_err": round(float(nmf.reconstruction_err_), 4),
            "mean_topic0": round(float(w[:, 0].mean()), 4),
        },
    }
