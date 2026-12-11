"""
service.py — the TicketPilot "brain" used by the API.

triage(text) does, in order:
  1. check the LRU cache        (same message seen recently? answer instantly)
  2. primary model -> intent + confidence   (config.PRIMARY_MODEL, chosen on real phrasing)
  3. urgency rules -> SLA minutes
  4. draft a grounded reply (RAG)
  5. router decides: auto-send the reply, or send the ticket to a human agent

submit(text)   = triage + act on the decision (auto-resolve, or queue for a human)
feedback(...)  = an agent confirms or corrects the AI's intent -> the router LEARNS live
Every prediction and every feedback is logged for monitoring (monitoring.py).

Thread safety: FastAPI runs normal endpoints in a thread pool, so two requests
can touch the cache, queue or router at the same moment. One lock protects them.
"""
import json
import os
import threading
import time
import uuid
from pathlib import Path

import numpy as np
import pandas as pd

from . import baseline, bandit, config
from .data import clean_text
from .monitoring import Monitor
from .retriever import ReplyDrafter
from .structures import LRUCache, SLAQueue, urgency_of


class TicketPilot:
    def __init__(self, live_dir=None):
        if config.PRIMARY_MODEL == "baseline_tfidf_lr":
            self.model = baseline.load()
        else:                                   # import torch only if it's really needed
            from .neural import NeuralIntentModel
            self.model = NeuralIntentModel.load()
        self.classes = set(self.model.classes_)

        # Live state lives in its own folder; start from the trained router the first time.
        self.live_dir = Path(live_dir or os.getenv("TICKETPILOT_LIVE_DIR") or config.LIVE_DIR)
        self.live_dir.mkdir(parents=True, exist_ok=True)
        src = self.live_dir if (self.live_dir / "router_alpha.npy").exists() else config.ARTIFACTS
        self.router = bandit.ThompsonRouter()
        self.router.alpha = np.load(src / "router_alpha.npy")
        self.router.beta = np.load(src / "router_beta.npy")

        kb = pd.read_csv(config.ARTIFACTS / "knowledge_base.csv.gz")
        self.category_of = dict(zip(kb.intent, kb.category))
        self.drafter = ReplyDrafter(kb.clean_text, kb.response, kb.intent)
        self.cache = LRUCache(capacity=1024)
        self.queue = SLAQueue()
        self.tickets = LRUCache(capacity=50_000)    # ticket_id -> what we predicted (for feedback)
        reference = json.load(open(config.ARTIFACTS / "reference.json"))["confidence_shares"]
        self.monitor = Monitor(self.live_dir / "live.db", reference)
        self.lock = threading.Lock()

    def triage(self, text: str) -> dict:
        start = time.perf_counter()
        cleaned = clean_text(text)
        key = (cleaned, text.isupper())          # shouting changes urgency, so it's part of the key
        with self.lock:
            cached = self.cache.get(key)
        if cached is not None:
            return {**cached, "cached": True,
                    "latency_ms": round((time.perf_counter() - start) * 1000, 3)}

        proba = self.model.predict_proba([cleaned])[0]
        intent = str(self.model.classes_[proba.argmax()])
        confidence = float(proba.max())
        top3 = np.argsort(proba)[::-1][:3]
        urgency = urgency_of(intent, text)
        with self.lock:
            arm = self.router.best_arm(bandit.context_of(confidence))
        result = {
            "intent": intent,
            "category": self.category_of.get(intent, "UNKNOWN"),
            "confidence": round(confidence, 4),
            "top3": [{"intent": str(self.model.classes_[i]), "p": round(float(proba[i]), 4)} for i in top3],
            "route": bandit.ARMS[arm],                   # "auto" or "human"
            "urgency": urgency,
            "sla_minutes": config.SLA_MINUTES[urgency],
            "draft": self.drafter.draft(cleaned, intent),
        }
        with self.lock:
            self.cache.put(key, result)
        return {**result, "cached": False,
                "latency_ms": round((time.perf_counter() - start) * 1000, 3)}

    def submit(self, text: str, force_human: bool = False) -> dict:
        result = self.triage(text)
        ticket_id = uuid.uuid4().hex[:8]
        self.monitor.log_prediction(ticket_id, result)
        with self.lock:
            self.tickets.put(ticket_id, {"intent": result["intent"],
                                         "bucket": bandit.context_of(result["confidence"])})
            if result["route"] == "human" or force_human:
                item = self.queue.add(ticket_id, text, result["intent"], result["urgency"])
                return {"ticket_id": ticket_id, "status": "queued",
                        "deadline": item.deadline.isoformat(timespec="seconds"), **result}
        return {"ticket_id": ticket_id, "status": "auto_resolved", **result}

    def feedback(self, ticket_id: str, correct_intent: str) -> dict:
        """An agent (or a customer re-opening a ticket) tells us the TRUE intent.
        That is the reward signal: was the model right in this confidence bucket?
        The router updates its Beta counts immediately — learning in production."""
        if correct_intent not in self.classes:
            raise ValueError(f"unknown intent '{correct_intent}'")
        with self.lock:
            record = self.tickets.get(ticket_id)
            if record is None:
                raise KeyError(ticket_id)
            bucket, was_right = record["bucket"], record["intent"] == correct_intent
            before = self.router.best_arm(bucket)
            self.router.update(bucket, 0, was_right, decay=config.ROUTER_DECAY)
            after = self.router.best_arm(bucket)
            np.save(self.live_dir / "router_alpha.npy", self.router.alpha)   # survive restarts
            np.save(self.live_dir / "router_beta.npy", self.router.beta)
            a, b = self.router.alpha[bucket, 0], self.router.beta[bucket, 0]
        self.monitor.log_feedback(ticket_id, record["intent"], correct_intent, bucket)
        return {"ticket_id": ticket_id, "model_was_correct": was_right,
                "confidence_bucket": bandit.BUCKET_NAMES[bucket],
                "estimated_auto_accuracy_now": round(float(a / (a + b)), 4),
                "bucket_decision_before": bandit.ARMS[before],
                "bucket_decision_now": bandit.ARMS[after]}

    def router_policy(self) -> list[dict]:
        with self.lock:
            return self.router.policy_table()
