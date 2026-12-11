"""
baseline.py — the FAST model: TF-IDF features + Logistic Regression (scikit-learn).

Why start with a baseline?  A simple, fast, explainable model tells you how hard
the problem really is. If a neural net can't clearly beat it, the neural net
isn't worth its extra cost.
"""
import time

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline

from . import config


def build(C: float = 10.0) -> Pipeline:
    """A scikit-learn Pipeline glues the steps together so the SAME
    preprocessing is applied at training time and at prediction time."""
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),    # single words + word pairs ("not working", "cancel order")
            min_df=2,              # ignore words seen only once (mostly noise)
            sublinear_tf=True,     # 1 + log(tf): a word repeated 5x isn't 5x as important
        )),
        ("clf", LogisticRegression(
            C=C,                   # inverse regularisation strength (bigger C = less regularisation)
            max_iter=2000,
        )),
    ])


def tune_and_train(X_train, y_train, X_val, y_val):
    """Pick C on the VALIDATION set (never the test set), then return the best model."""
    results = {}
    best_model, best_f1 = None, -1.0
    for C in [1.0, 10.0, 30.0]:
        model = build(C).fit(X_train, y_train)
        f1 = f1_score(y_val, model.predict(X_val), average="macro")
        results[C] = round(float(f1), 4)
        if f1 > best_f1:
            best_model, best_f1 = model, f1
    return best_model, results


def predict_with_confidence(model, texts):
    """Return (labels, confidence, full probability matrix).
    Confidence = probability of the top class."""
    proba = model.predict_proba(texts)
    idx = proba.argmax(axis=1)
    return model.classes_[idx], proba.max(axis=1), proba


def latency_ms(model, texts, repeats=3) -> float:
    """Average milliseconds to classify ONE ticket (measured one at a time,
    like a live API call)."""
    sample = list(texts[:300])
    best = np.inf
    for _ in range(repeats):
        start = time.perf_counter()
        for t in sample:
            model.predict_proba([t])
        best = min(best, (time.perf_counter() - start) / len(sample) * 1000)
    return float(best)


def save(model, path=config.ARTIFACTS / "baseline.joblib"):
    joblib.dump(model, path)


def load(path=config.ARTIFACTS / "baseline.joblib"):
    return joblib.load(path)
