"""Tiny built-in datasets for method demos. Owned by the my_ml package."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.datasets import (
    make_blobs,
    make_classification,
    make_moons,
    make_regression,
)


RNG = np.random.default_rng(42)


def tabular_classification(n: int = 400) -> tuple[pd.DataFrame, np.ndarray]:
    x, y = make_classification(
        n_samples=n,
        n_features=8,
        n_informative=5,
        n_redundant=1,
        n_clusters_per_class=1,
        weights=[0.7, 0.3],
        random_state=42,
    )
    cols = [f"f{i}" for i in range(x.shape[1])]
    frame = pd.DataFrame(x, columns=cols)
    frame["city"] = RNG.choice(["msk", "spb", "kzn"], size=n)
    return frame, y


def tabular_regression(n: int = 400) -> tuple[pd.DataFrame, np.ndarray]:
    x, y = make_regression(
        n_samples=n,
        n_features=8,
        n_informative=5,
        noise=8.0,
        random_state=42,
    )
    cols = [f"f{i}" for i in range(x.shape[1])]
    frame = pd.DataFrame(x, columns=cols)
    frame["city"] = RNG.choice(["msk", "spb", "kzn"], size=n)
    return frame, y


def blobs(n: int = 360) -> np.ndarray:
    x, _ = make_blobs(n_samples=n, centers=3, cluster_std=0.9, random_state=42)
    return x


def moons(n: int = 300) -> np.ndarray:
    x, _ = make_moons(n_samples=n, noise=0.08, random_state=42)
    return x


def anomaly_table(n: int = 400, n_out: int = 20) -> np.ndarray:
    normal = RNG.normal(0.0, 1.0, size=(n - n_out, 4))
    outliers = RNG.normal(6.0, 0.4, size=(n_out, 4))
    return np.vstack([normal, outliers])


def series_seasonal(n: int = 120) -> np.ndarray:
    t = np.arange(n)
    season = 8.0 * np.sin(2 * np.pi * t / 12.0)
    trend = 0.15 * t
    noise = RNG.normal(0.0, 0.6, size=n)
    return trend + season + 20.0 + noise


def series_intermittent(n: int = 120) -> np.ndarray:
    y = np.zeros(n)
    hits = RNG.random(n) < 0.18
    y[hits] = RNG.integers(1, 6, size=int(hits.sum()))
    return y


def texts() -> tuple[list[str], np.ndarray]:
    docs = [
        "насос гудит и греется подшипник",
        "заменить масло в редукторе насоса",
        "температура подшипника выше нормы",
        "счет на оплату поставки клапана",
        "акт сверки и счет за квартал",
        "просрочен платеж по договору поставки",
        "трещина на корпусе после вибрации",
        "вибрация насоса и люфт муфты",
        "оплата счета и закрывающие документы",
        "договор поставки клапанов на склад",
        "перегрев двигателя и запах гари",
        "бухгалтер запросил акт и счет",
    ]
    labels = np.array([0, 0, 0, 1, 1, 1, 0, 0, 1, 1, 0, 1])
    return docs, labels


def search_corpus() -> tuple[list[str], str]:
    docs = [
        "замена подшипника насоса и смазка",
        "счет на оплату клапана",
        "вибрация редуктора и люфт муфты",
        "акт сверки за квартал",
        "перегрев двигателя насоса",
    ]
    return docs, "насос подшипник вибрация"


def ratings() -> pd.DataFrame:
    rows = []
    users = [f"u{i}" for i in range(1, 9)]
    items = [f"i{j}" for j in range(1, 7)]
    for user in users:
        liked = RNG.choice(items, size=3, replace=False)
        for item in items:
            rows.append(
                {
                    "user": user,
                    "item": item,
                    "rating": 1.0 if item in liked else 0.0,
                    "item_text": f"{item} насос клапан" if item < "i4" else f"{item} счет акт",
                }
            )
    return pd.DataFrame(rows)


def transactions() -> list[list[str]]:
    return [
        ["насос", "клапан", "акт"],
        ["насос", "клапан"],
        ["насос", "подшипник"],
        ["счет", "акт"],
        ["счет", "акт", "договор"],
        ["клапан", "акт"],
        ["насос", "клапан", "подшипник"],
        ["счет", "договор"],
    ]


def survival_table(n: int = 240) -> pd.DataFrame:
    age = RNG.normal(50, 8, size=n)
    risk = RNG.integers(0, 2, size=n)
    time = RNG.exponential(scale=np.where(risk == 1, 12.0, 24.0))
    censored = RNG.random(n) < 0.25
    event = (~censored).astype(int)
    return pd.DataFrame({"age": age, "risk": risk, "time": time, "event": event})


def image_pair() -> tuple[np.ndarray, np.ndarray]:
    canvas = np.full((96, 96), 30, dtype=np.uint8)
    canvas[28:68, 28:68] = 200
    canvas[40:56, 40:56] = 40
    templ = canvas[28:68, 28:68].copy()
    return canvas, templ


def image_classes(n_per: int = 24) -> tuple[np.ndarray, np.ndarray]:
    images = []
    labels = []
    for label, fill in ((0, 40), (1, 200)):
        for _ in range(n_per):
            img = np.full((48, 48), 20, dtype=np.uint8)
            shift = int(RNG.integers(-2, 3))
            img[12 + shift : 36 + shift, 12:36] = fill
            noise = RNG.integers(0, 12, size=img.shape, dtype=np.uint8)
            images.append(np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8))
            labels.append(label)
    return np.stack(images), np.array(labels)


def video_frames(n: int = 16) -> list[np.ndarray]:
    frames = []
    for i in range(n):
        frame = np.full((64, 64), 25, dtype=np.uint8)
        if i >= 8:
            frame[20:40, 20 + i : 40 + i] = 220
        frames.append(frame)
    return frames
