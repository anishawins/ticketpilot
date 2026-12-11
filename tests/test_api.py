"""End-to-end API tests. Skipped until the pipeline has produced the trained models."""
import pytest

from ticketpilot import config

pytestmark = pytest.mark.skipif(not (config.ARTIFACTS / "neural.pt").exists(),
                                reason="run `python -m ticketpilot.pipeline` first")


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    import os
    os.environ["TICKETPILOT_LIVE_DIR"] = str(tmp_path_factory.mktemp("live"))   # never touch real live state
    from fastapi.testclient import TestClient
    from ticketpilot.api import app
    with TestClient(app) as c:        # 'with' runs the startup (model loading)
        yield c


def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "models_loaded": True}


def test_triage_returns_full_result(client):
    d = client.post("/triage", json={"text": "how can I get my money back for order 123"}).json()
    assert d["intent"] in {"get_refund", "track_refund", "check_refund_policy"}
    assert d["urgency"] in {"low", "normal", "high", "critical"}
    assert d["route"] in {"auto", "human"} and d["draft"]["reply"]


def test_second_identical_request_hits_the_cache(client):
    client.post("/triage", json={"text": "i forgot my password help"})
    assert client.post("/triage", json={"text": "I forgot my password  help"}).json()["cached"] is True


def test_empty_text_is_rejected(client):
    assert client.post("/triage", json={"text": ""}).status_code == 422


def test_confident_ticket_is_auto_resolved(client):
    d = client.post("/tickets", json={"text": "how can I get my money back for order 123"}).json()
    assert d["status"] == "auto_resolved"


def test_queue_serves_most_urgent_first(client):
    while client.post("/queue/next").status_code == 200:      # empty the queue
        pass
    client.post("/tickets", json={"text": "I want to subscribe to your newsletter", "force_human": True})
    client.post("/tickets", json={"text": "payment issue, card got charged two times ASAP", "force_human": True})
    first = client.post("/queue/next").json()
    assert first["urgency"] == "critical"
    assert client.post("/queue/next").json()["urgency"] == "low"
    assert client.post("/queue/next").status_code == 404


def test_feedback_updates_the_router_live(client):
    t = client.post("/tickets", json={"text": "how can I get my money back for order 123"}).json()
    before = client.get("/router").json()
    r = client.post("/feedback", json={"ticket_id": t["ticket_id"], "correct_intent": "track_refund"}).json()
    assert r["model_was_correct"] is False
    after = client.get("/router").json()
    bucket = [i for i, b in enumerate(after) if b["confidence_bucket"] == r["confidence_bucket"]][0]
    assert after[bucket]["est_auto_accuracy"] < before[bucket]["est_auto_accuracy"]   # trust went DOWN


def test_feedback_rejects_unknown_ticket_and_intent(client):
    t = client.post("/tickets", json={"text": "reset my password"}).json()
    assert client.post("/feedback", json={"ticket_id": "nope", "correct_intent": "review"}).status_code == 404
    assert client.post("/feedback", json={"ticket_id": t["ticket_id"], "correct_intent": "dance"}).status_code == 422


def test_metrics_report_monitoring_and_drift(client):
    m = client.get("/metrics").json()
    assert m["predictions"] >= 1 and 0 <= m["automation_rate"] <= 1
    assert m["drift"]["status"] in {"not_enough_data", "stable", "watch", "ALERT"}
