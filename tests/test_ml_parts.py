"""Tests for data cleaning, BM25 retrieval, the bandit router and the statistics."""
import numpy as np
import pandas as pd

from ticketpilot import bandit, evaluate
from ticketpilot.data import clean, clean_text, split
from ticketpilot.retriever import BM25, ReplyDrafter


def test_clean_text_replaces_placeholders_and_lowercases():
    assert clean_text("Where is order {{Order Number}}??  ") == "where is order placeholder ??"


def test_clean_removes_duplicates_before_split():
    df = pd.DataFrame({"text": ["Hi", "hi ", "Bye", None], "intent": ["a", "a", "b", "b"],
                       "category": ["X"] * 4, "flags": ["B"] * 4, "response": ["r"] * 4})
    out, report = clean(df)
    assert report["duplicates_removed"] == 1 and len(out) == 2


def test_split_is_stratified_and_complete():
    df = pd.DataFrame({"clean_text": [f"t{i}" for i in range(200)],
                       "intent": ["a"] * 100 + ["b"] * 100})
    out = split(df)
    assert set(out["split"]) == {"train", "val", "test"}
    for s in ["train", "val", "test"]:
        part = out[out.split == s]
        assert abs((part.intent == "a").mean() - 0.5) < 0.05


def test_bm25_ranks_the_relevant_doc_first():
    bm = BM25(["how do i get a refund", "track my order please", "change my password"])
    assert bm.search("refund my money", k=1)[0][0] == 0


def test_drafter_intent_filter_and_slot_filling():
    d = ReplyDrafter(["refund please", "refund status"],
                     ["Visit {{Website URL}} for refunds", "Order {{Order Number}} refund is on its way"],
                     ["get_refund", "track_refund"])
    out = d.draft("refund status", intent="track_refund")
    assert out["reply"] == "Order [Order Number] refund is on its way"
    assert "www." in d.fill_slots("{{Website URL}}")


def test_router_sends_only_unreliable_buckets_to_humans():
    rng = np.random.default_rng(0)
    n = 4000
    ctx = rng.integers(0, 2, n)                      # ctx 0 = model reliable, ctx 1 = unreliable
    auto_ok = np.where(ctx == 0, rng.random(n) < 0.99, rng.random(n) < 0.5)
    r = bandit.ThompsonRouter(costs=[0.0, 0.2], n_contexts=2)
    bandit.simulate(r, ctx, auto_ok)
    assert r.best_arm(0) == 0 and r.best_arm(1) == 1


def test_typo_injection_is_reproducible_and_changes_text():
    from ticketpilot.noise import corrupt
    s = "i would like to cancel my order please"
    assert corrupt(s, 1.0, seed=1) == corrupt(s, 1.0, seed=1)
    assert corrupt(s, 1.0, seed=1) != s and corrupt(s, 0.0, seed=1) == s


def test_mcnemar_detects_a_clearly_better_model():
    y = np.array(["a"] * 200)
    worse = np.array(["a"] * 140 + ["b"] * 60)
    better = np.array(["a"] * 195 + ["b"] * 5)
    assert evaluate.mcnemar(y, worse, better)["p_value"] < 0.001


def test_ece_is_zero_for_perfectly_calibrated_confident_model():
    proba = np.array([[1.0, 0.0], [0.0, 1.0]])
    assert evaluate.calibration(np.array(["a", "b"]), proba, ["a", "b"])["ece"] == 0.0


def test_bootstrap_ci_contains_the_point_estimate():
    y = np.array(["a", "b"] * 100)
    pred = y.copy(); pred[:20] = "b"
    lo, hi = evaluate.bootstrap_ci(y, pred, "accuracy", n=300)
    assert lo <= (pred == y).mean() <= hi


def test_psi_is_zero_for_same_distribution_and_alerts_on_shift():
    from ticketpilot.monitoring import psi
    ref = [0.01, 0.01, 0.03, 0.10, 0.85]
    assert psi(ref, ref) == 0
    assert psi(ref, [0.11, 0.09, 0.10, 0.17, 0.53]) > 0.2       # messy traffic -> ALERT


def test_router_decay_lets_new_evidence_win():
    r = bandit.ThompsonRouter(costs=[0.0, 0.2], n_contexts=1)
    for _ in range(500):
        r.update(0, 0, True, decay=0.99)          # long history: model always right
    for _ in range(300):
        r.update(0, 0, False, decay=0.99)         # then it starts failing (drift)
    assert r.best_arm(0) == 1                     # router switched to humans
