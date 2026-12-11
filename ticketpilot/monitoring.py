"""
monitoring.py — production monitoring: log every prediction and detect DATA DRIFT.

Why?  A model doesn't break with an error message. It silently gets worse as
customers start writing differently (new product, new slang, a bad app update
causing new complaints). The only way to notice is to watch the live inputs.

What we watch:
  * automation rate, average confidence, latency, intent mix
  * the CONFIDENCE DISTRIBUTION of live traffic vs. the training-time reference,
    compared with the Population Stability Index (PSI)

PSI = sum over buckets of (live% - ref%) * ln(live% / ref%)
    < 0.10  stable
    0.10 - 0.20  watch: something is changing
    > 0.20  ALERT: live data no longer looks like training data -> investigate / retrain
(These cut-offs are the standard rule of thumb from credit-risk model monitoring.)
"""
import math
import sqlite3
import threading
import time
from collections import Counter, deque

from . import bandit

PSI_WATCH, PSI_ALERT = 0.10, 0.20
MIN_FOR_DRIFT = 200            # don't judge drift on a handful of tickets


def psi(reference: list[float], live: list[float], eps: float = 1e-4) -> float:
    total = 0.0
    for r, l in zip(reference, live):
        r, l = max(r, eps), max(l, eps)          # avoid log(0)
        total += (l - r) * math.log(l / r)
    return total


class Monitor:
    def __init__(self, db_path, reference_conf_shares: list[float], window: int = 1000):
        self.reference = reference_conf_shares
        self.window = deque(maxlen=window)          # last N predictions (sliding window)
        self.counts = Counter()
        self.intents = Counter()
        self.latency_total = 0.0
        self.lock = threading.Lock()
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.conn.executescript("""
            CREATE TABLE IF NOT EXISTS prediction_log (
                ts REAL, ticket_id TEXT, intent TEXT, confidence REAL, bucket INTEGER,
                route TEXT, urgency TEXT, latency_ms REAL, cached INTEGER);
            CREATE TABLE IF NOT EXISTS feedback_log (
                ts REAL, ticket_id TEXT, predicted TEXT, correct TEXT, bucket INTEGER, model_correct INTEGER);
        """)

    def log_prediction(self, ticket_id, result: dict) -> None:
        bucket = bandit.context_of(result["confidence"])
        with self.lock:
            self.window.append(bucket)
            self.counts["predictions"] += 1
            self.counts["auto" if result["route"] == "auto" else "human"] += 1
            self.counts["cached"] += int(result.get("cached", False))
            self.intents[result["intent"]] += 1
            self.latency_total += result["latency_ms"]
            self.conn.execute("INSERT INTO prediction_log VALUES (?,?,?,?,?,?,?,?,?)",
                              (time.time(), ticket_id, result["intent"], result["confidence"], bucket,
                               result["route"], result["urgency"], result["latency_ms"],
                               int(result.get("cached", False))))
            self.conn.commit()

    def log_feedback(self, ticket_id, predicted, correct, bucket) -> None:
        with self.lock:
            self.counts["feedback"] += 1
            self.counts["feedback_model_correct"] += int(predicted == correct)
            self.conn.execute("INSERT INTO feedback_log VALUES (?,?,?,?,?,?)",
                              (time.time(), ticket_id, predicted, correct, bucket, int(predicted == correct)))
            self.conn.commit()

    def drift(self) -> dict:
        n = len(self.window)
        live = [sum(1 for b in self.window if b == k) / n if n else 0.0 for k in range(len(self.reference))]
        score = psi(self.reference, live) if n else 0.0
        if n < MIN_FOR_DRIFT:
            status = "not_enough_data"
        elif score > PSI_ALERT:
            status = "ALERT"
        elif score > PSI_WATCH:
            status = "watch"
        else:
            status = "stable"
        return {"window_size": n, "psi": round(score, 4), "status": status,
                "live_confidence_shares": dict(zip(bandit.BUCKET_NAMES, [round(x, 4) for x in live])),
                "reference_confidence_shares": dict(zip(bandit.BUCKET_NAMES, self.reference))}

    def metrics(self) -> dict:
        with self.lock:
            c, n = self.counts, max(self.counts["predictions"], 1)
            return {
                "predictions": c["predictions"],
                "automation_rate": round(c["auto"] / n, 4),
                "cache_hit_rate": round(c["cached"] / n, 4),
                "avg_latency_ms": round(self.latency_total / n, 3),
                "top_intents": self.intents.most_common(5),
                "feedback_received": c["feedback"],
                "model_accuracy_on_feedback": (round(c["feedback_model_correct"] / c["feedback"], 4)
                                               if c["feedback"] else None),
                "drift": self.drift(),
            }
