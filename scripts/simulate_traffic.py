"""
simulate_traffic.py — a live demo of monitoring + online learning, through the real API.

    python scripts/simulate_traffic.py

Phase 1: 600 normal tickets  -> drift status should be "stable"
Phase 2: 600 messy tickets (30% typos) -> PSI rises -> drift status "ALERT"
Agents send feedback on every ticket, so the router keeps learning live.
Uses a temporary live folder, so your real live state is untouched.
"""
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ["TICKETPILOT_LIVE_DIR"] = tempfile.mkdtemp()

from fastapi.testclient import TestClient  # noqa: E402

from ticketpilot import data, noise        # noqa: E402
from ticketpilot.api import app            # noqa: E402

df, _ = data.clean(data.load_raw())
test = data.split(df).query("split == 'test'").sample(1200, random_state=7)
clean, messy = test.iloc[:600], test.iloc[600:]
messy_text = noise.corrupt_all(list(messy.clean_text), 0.3, seed=1)


def run(client, texts, intents, label):
    for text, intent in zip(texts, intents):
        t = client.post("/tickets", json={"text": text}).json()
        client.post("/feedback", json={"ticket_id": t["ticket_id"], "correct_intent": intent})
    m = client.get("/metrics").json()
    d = m["drift"]
    print(f"\n== after {label} ==")
    print(f"automation rate {m['automation_rate']:.1%} | model accuracy on feedback "
          f"{m['model_accuracy_on_feedback']:.1%} | avg latency {m['avg_latency_ms']} ms")
    print(f"drift: PSI = {d['psi']} -> {d['status']}  (window {d['window_size']})")
    print("router:", [(b["confidence_bucket"], b["decision"], b["est_auto_accuracy"]) for b in client.get("/router").json()])


with TestClient(app) as client:
    run(client, list(clean.clean_text), list(clean.intent), "600 normal tickets")
    run(client, messy_text, list(messy.intent), "600 messy tickets (30% typos)")
