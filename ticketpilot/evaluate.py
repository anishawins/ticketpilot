"""
evaluate.py — metrics + statistics.

Four questions this file answers:
  1. How good is each model?                 -> accuracy, macro-F1, per-class report
  2. How sure are we about that number?      -> bootstrap 95% confidence interval
  3. Is model B REALLY better than model A?  -> McNemar's test (paired significance test)
  4. When the model says "90% sure", is it right 90% of the time?  -> calibration (ECE)
"""
import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, classification_report, f1_score

from . import config


def basic_metrics(y_true, y_pred) -> dict:
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        # MACRO F1 = average F1 over intents, every intent counts equally.
        # Accuracy can hide a model that ignores a small intent; macro-F1 can't.
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 4),
    }


def bootstrap_ci(y_true, y_pred, metric="macro_f1", n=config.N_BOOTSTRAP, seed=config.SEED):
    """BOOTSTRAP: resample the test set WITH replacement n times, recompute
    the metric each time, and take the 2.5th and 97.5th percentiles.
    That range is a 95% confidence interval: how much the score would wobble
    on a different sample of tickets."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    rng = np.random.default_rng(seed)
    scores = []
    for _ in range(n):
        idx = rng.integers(0, len(y_true), len(y_true))
        if metric == "accuracy":
            scores.append((y_true[idx] == y_pred[idx]).mean())
        else:
            scores.append(f1_score(y_true[idx], y_pred[idx], average="macro"))
    lo, hi = np.percentile(scores, [2.5, 97.5])
    return round(float(lo), 4), round(float(hi), 4)


def mcnemar(y_true, pred_a, pred_b) -> dict:
    """McNEMAR'S TEST compares two models on the SAME tickets.
    Only disagreements matter:
        b = tickets A got right and B got wrong
        c = tickets A got wrong and B got right
    If the models were equally good, b and c would be a 50/50 coin flip.
    The exact binomial test tells us how unlikely the observed split is."""
    y_true = np.asarray(y_true)
    a_ok = np.asarray(pred_a) == y_true
    b_ok = np.asarray(pred_b) == y_true
    b = int(np.sum(a_ok & ~b_ok))
    c = int(np.sum(~a_ok & b_ok))
    p = binomtest(min(b, c), b + c, 0.5).pvalue if b + c > 0 else 1.0
    return {"a_right_b_wrong": b, "a_wrong_b_right": c, "p_value": float(p)}


def calibration(y_true, proba, classes, bins=config.CALIBRATION_BINS) -> dict:
    """EXPECTED CALIBRATION ERROR (ECE).
    Group predictions by confidence (0-10%, 10-20%, ... 90-100%).
    In each group compare average confidence with actual accuracy.
    ECE = weighted average gap. 0 = perfectly honest confidence."""
    y_true = np.asarray(y_true)
    conf = proba.max(axis=1)
    correct = (np.asarray(classes)[proba.argmax(axis=1)] == y_true).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    ece, table = 0.0, []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (conf > lo) & (conf <= hi)
        if mask.sum() == 0:
            continue
        gap = abs(conf[mask].mean() - correct[mask].mean())
        ece += mask.mean() * gap
        table.append({"bin": f"{lo:.1f}-{hi:.1f}", "n": int(mask.sum()),
                      "avg_confidence": round(float(conf[mask].mean()), 4),
                      "accuracy": round(float(correct[mask].mean()), 4)})
    return {"ece": round(float(ece), 4), "bins": table}


def per_class(y_true, y_pred) -> dict:
    return classification_report(y_true, y_pred, output_dict=True, zero_division=0)


def by_slice(df, pred_col: str, slice_col: str = "flags") -> list[dict]:
    """Accuracy on sub-groups of tickets (e.g. tickets with typos vs without).
    Averages hide weak spots; slices find them."""
    out = []
    for letter in sorted(set("".join(df[slice_col]))):
        mask = df[slice_col].str.contains(letter, regex=False)
        if mask.sum() < 30:
            continue
        sub = df[mask]
        out.append({"flag": letter, "n": int(mask.sum()),
                    "accuracy": round(float((sub[pred_col] == sub["intent"]).mean()), 4)})
    return out
