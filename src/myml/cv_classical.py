"""Classical computer vision without neural networks. Owned by the my_ml package."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from skimage.feature import hog
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from myml.demo_data import image_classes, image_pair, video_frames


def _hog(img: np.ndarray) -> np.ndarray:
    return hog(
        img,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        feature_vector=True,
    )


def run_template_match() -> dict[str, Any]:
    image, templ = image_pair()
    result = cv2.matchTemplate(image, templ, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(result)
    return {
        "task": "template_match",
        "metrics": {
            "score": round(float(max_val), 4),
            "x": int(max_loc[0]),
            "y": int(max_loc[1]),
        },
    }


def run_hog_svm() -> dict[str, Any]:
    images, y = image_classes()
    feats = np.stack([_hog(img) for img in images])
    x_train, x_test, y_train, y_test = train_test_split(
        feats, y, test_size=0.25, random_state=42, stratify=y
    )
    pipe = Pipeline([("scaler", StandardScaler()), ("svm", LinearSVC())])
    pipe.fit(x_train, y_train)
    pred = pipe.predict(x_test)
    return {
        "task": "image_classification",
        "metrics": {"accuracy": round(float(accuracy_score(y_test, pred)), 4)},
    }


def run_orb_match() -> dict[str, Any]:
    image, templ = image_pair()
    orb = cv2.ORB_create(nfeatures=200)
    k1, d1 = orb.detectAndCompute(templ, None)
    k2, d2 = orb.detectAndCompute(image, None)
    if d1 is None or d2 is None:
        matches = 0
    else:
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        matches = len(matcher.match(d1, d2))
    return {
        "task": "image_match",
        "metrics": {"keypoints_template": len(k1), "matches": int(matches)},
    }


def run_color_hist() -> dict[str, Any]:
    images, y = image_classes()
    feats = []
    for img in images:
        hist = cv2.calcHist([img], [0], None, [16], [0, 256]).reshape(-1)
        hist = hist / (hist.sum() + 1e-6)
        feats.append(hist)
    x = np.stack(feats)
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.25, random_state=42, stratify=y
    )
    clf = LinearSVC()
    clf.fit(x_train, y_train)
    pred = clf.predict(x_test)
    return {
        "task": "image_classification",
        "metrics": {"accuracy": round(float(accuracy_score(y_test, pred)), 4)},
    }


def run_mog2() -> dict[str, Any]:
    subtractor = cv2.createBackgroundSubtractorMOG2(history=8, varThreshold=16)
    masks = [subtractor.apply(frame) for frame in video_frames()]
    late = masks[-1]
    fg_ratio = float((late > 0).mean())
    return {"task": "background", "metrics": {"fg_ratio_last": round(fg_ratio, 4)}}


def run_watershed() -> dict[str, Any]:
    image, _ = image_pair()
    blur = cv2.GaussianBlur(image, (5, 5), 0)
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = np.ones((3, 3), np.uint8)
    sure_bg = cv2.dilate(thresh, kernel, iterations=2)
    dist = cv2.distanceTransform(thresh, cv2.DIST_L2, 5)
    _, sure_fg = cv2.threshold(dist, 0.4 * dist.max(), 255, 0)
    sure_fg = sure_fg.astype(np.uint8)
    unknown = cv2.subtract(sure_bg, sure_fg)
    _, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1
    markers[unknown == 255] = 0
    color = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    markers = cv2.watershed(color, markers)
    n_regions = int(len(np.unique(markers)) - 1)
    return {"task": "segmentation", "metrics": {"n_regions": n_regions}}


def run_grabcut() -> dict[str, Any]:
    image, _ = image_pair()
    color = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    mask = np.zeros(image.shape, np.uint8)
    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    rect = (20, 20, 56, 56)
    cv2.grabCut(color, mask, rect, bgd, fgd, 3, cv2.GC_INIT_WITH_RECT)
    fg = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 1, 0)
    return {"task": "segmentation", "metrics": {"fg_ratio": round(float(fg.mean()), 4)}}
