"""
pipeline.py — runs the WHOLE project end to end and writes artifacts/results.json.

    python -m ticketpilot.pipeline

Steps:
  1. load + clean + de-duplicate + split          (data.py)
  2. store in SQLite                               (db.py)
  3. train + tune the fast model                   (baseline.py)
  4. train the neural model                        (neural.py)
  5. evaluate both on the TEST set + statistics    (evaluate.py)
  6. evaluate retrieval for reply drafting         (retriever.py)
  7. robustness stress test with injected typos    (noise.py)
  8. learn + compare automation-routing policies   (bandit.py)
  9. run the SQL analytics                         (sql/analytics.sql)
"""
import json
import time

import numpy as np
import pandas as pd

from . import baseline, bandit, config, data, db, evaluate, noise
from .neural import NeuralIntentModel
from .retriever import ReplyDrafter


def main():
    t0 = time.time()
    config.ARTIFACTS.mkdir(exist_ok=True)
    results = {}

    # 1. data -------------------------------------------------------------
    print("[1/9] Loading and cleaning data")
    df, report = data.clean(data.load_raw())
    df = data.split(df)
    report["split_sizes"] = df["split"].value_counts().to_dict()
    results["data"] = report
    print("     ", report)
    train, val, test = (df[df.split == s] for s in ("train", "val", "test"))

    # 2. SQL ----------------------------------------------------------------
    print("[2/9] Writing tickets to SQLite")
    conn = db.connect()
    db.save_tickets(conn, df)

    # 3. baseline -------------------------------------------------------------
    print("[3/9] Training TF-IDF + Logistic Regression (tuning C on validation)")
    fast, tuning = baseline.tune_and_train(train.clean_text, train.intent, val.clean_text, val.intent)
    baseline.save(fast)
    results["baseline_tuning_val_macro_f1"] = tuning
    print("      val macro-F1 by C:", tuning)

    # 4. neural ---------------------------------------------------------------
    print("[4/9] Training fastText-style neural network (PyTorch)")
    start = time.time()
    neural = NeuralIntentModel(df.intent.unique()).fit(
        list(train.clean_text), list(train.intent), list(val.clean_text), list(val.intent))
    neural.save()
    results["neural_training"] = {"seconds": round(time.time() - start, 1), "history": neural.history}

    # 5. evaluation ------------------------------------------------------------
    print("[5/9] Evaluating on the held-out TEST set")
    X, y = list(test.clean_text), np.asarray(test.intent)
    pred_fast, conf_fast, proba_fast = baseline.predict_with_confidence(fast, X)
    proba_neural = neural.predict_proba(X)
    pred_neural = neural.classes_[proba_neural.argmax(1)]
    assert list(fast.classes_) == list(neural.classes_), "class order must match to average"
    proba_ens = (proba_fast + proba_neural) / 2            # ENSEMBLE = average probabilities
    pred_ens = neural.classes_[proba_ens.argmax(1)]

    lat_fast = baseline.latency_ms(fast, X)
    lat_neural = neural.latency_ms(X)
    models = {"baseline_tfidf_lr": (pred_fast, proba_fast, lat_fast),
              "neural_fasttext": (pred_neural, proba_neural, lat_neural),
              "ensemble": (pred_ens, proba_ens, lat_fast + lat_neural)}
    results["models"] = {}
    test = test.copy()
    for name, (pred, proba, lat) in models.items():
        m = evaluate.basic_metrics(y, pred)
        m["macro_f1_95ci"] = evaluate.bootstrap_ci(y, pred, "macro_f1")
        m["accuracy_95ci"] = evaluate.bootstrap_ci(y, pred, "accuracy")
        cal = evaluate.calibration(y, proba, neural.classes_)
        m["ece"], m["calibration_bins"] = cal["ece"], cal["bins"]
        m["latency_ms_per_ticket"] = round(lat, 3)
        test[f"pred_{name}"] = pred
        m["accuracy_by_flag"] = evaluate.by_slice(test, f"pred_{name}")
        results["models"][name] = m
        db.save_predictions(conn, test.index, name, pred, proba.max(1))
        print(f"      {name:18s} acc={m['accuracy']} macroF1={m['macro_f1']} "
              f"CI={m['macro_f1_95ci']} ECE={m['ece']} latency={lat:.3f}ms")
    results["mcnemar_baseline_vs_neural"] = evaluate.mcnemar(y, pred_fast, pred_neural)
    results["mcnemar_baseline_vs_ensemble"] = evaluate.mcnemar(y, pred_fast, pred_ens)
    report_fast = evaluate.per_class(y, pred_fast)
    results["per_intent_f1_baseline"] = {k: round(v["f1-score"], 4) for k, v in report_fast.items()
                                         if isinstance(v, dict) and k not in ("macro avg", "weighted avg")}
    print("      McNemar baseline vs neural:", results["mcnemar_baseline_vs_neural"])

    # 6. retrieval ---------------------------------------------------------------
    print("[6/9] Evaluating BM25 retrieval for reply drafting")
    drafter = ReplyDrafter(train.clean_text, train.response, train.intent)
    sample = test.sample(min(2000, len(test)), random_state=config.SEED)
    hit_plain = hit_filtered = 0
    start = time.time()
    for text, true_intent, guess in zip(sample.clean_text, sample.intent, sample["pred_neural_fasttext"]):
        top = drafter.retrieve(text, k=1)
        hit_plain += bool(top) and top[0]["intent"] == true_intent
        top = drafter.retrieve(text, intent=guess, k=1)
        hit_filtered += bool(top) and top[0]["intent"] == true_intent
    results["retrieval"] = {
        "n_queries": len(sample),
        "kb_size": len(train),
        "top1_intent_match_plain_bm25": round(hit_plain / len(sample), 4),
        "top1_intent_match_with_intent_filter": round(hit_filtered / len(sample), 4),
        "ms_per_query": round((time.time() - start) / (2 * len(sample)) * 1000, 3)}
    print("     ", results["retrieval"])

    # 7. robustness stress test ------------------------------------------------
    print("[7/9] Robustness stress test: inject typos into the test set")
    results["stress_test"] = []
    for rate in config.NOISE_LEVELS:
        Xn = noise.corrupt_all(X, rate, seed=config.SEED) if rate else X
        pf = fast.predict_proba(Xn)
        pn = neural.predict_proba(Xn)
        row = {"typo_rate": rate}
        for name, proba in [("baseline_tfidf_lr", pf), ("neural_fasttext", pn), ("ensemble", (pf + pn) / 2)]:
            row[name] = evaluate.basic_metrics(y, neural.classes_[proba.argmax(1)])["accuracy"]
        results["stress_test"].append(row)
        print("     ", row)

    # 8. router ----------------------------------------------------------------
    print("[8/9] Learning the automation router (contextual bandit)")
    # The router sits on top of the PRIMARY model (config.PRIMARY_MODEL).
    primary = fast if config.PRIMARY_MODEL == "baseline_tfidf_lr" else neural
    def outcomes(texts, labels):
        proba = primary.predict_proba(texts)
        conf = proba.max(1)
        ctx = np.array([bandit.context_of(c) for c in conf])
        return ctx, conf, neural.classes_[proba.argmax(1)] == np.asarray(labels)

    val_X, val_y = list(val.clean_text), list(val.intent)
    val_noisy = noise.corrupt_all(val_X, config.ROUTER_NOISE, seed=config.SEED + 1)
    test_noisy = noise.corrupt_all(X, config.ROUTER_NOISE, seed=config.SEED + 2)
    # training traffic = clean val + messy val (a realistic mix)
    ctx_c, conf_c, ok_c = outcomes(val_X, val_y)
    ctx_n, conf_n, ok_n = outcomes(val_noisy, val_y)
    ctx_mix, conf_mix, ok_mix = (np.concatenate(p) for p in [(ctx_c, ctx_n), (conf_c, conf_n), (ok_c, ok_n)])

    # (a) a hand-tuned confidence THRESHOLD rule (strong, honest baseline)
    best_t, best_r = None, -np.inf
    for t in np.arange(0.30, 1.0, 0.05):
        r = bandit.evaluate_policy(conf_mix < t, ok_mix)["avg_reward"]
        if r > best_r:
            best_t, best_r = round(float(t), 2), r
    # (b) bandits learn ONLINE on the validation stream, then are frozen and tested
    ts, eg = bandit.ThompsonRouter(), bandit.EpsilonGreedyRouter()
    learn_ts = bandit.simulate(ts, ctx_mix, ok_mix)
    learn_eg = bandit.simulate(eg, ctx_mix, ok_mix)

    def policies(ctx, conf, ok):
        return {
            "always_auto": bandit.evaluate_policy(np.zeros(len(ok), bool), ok),
            "always_human": bandit.evaluate_policy(np.ones(len(ok), bool), ok),
            "threshold_rule": bandit.evaluate_policy(conf < best_t, ok),
            "epsilon_greedy": bandit.evaluate_policy(np.array([eg.best_arm(c) for c in ctx]) == 1, ok),
            "thompson_sampling": bandit.evaluate_policy(np.array([ts.best_arm(c) for c in ctx]) == 1, ok),
            "oracle_upper_bound": bandit.evaluate_policy(~ok, ok),
        }
    ctx_tc, conf_tc, ok_tc = outcomes(X, y)
    ctx_tn, conf_tn, ok_tn = outcomes(test_noisy, y)

    # (c) DRIFT demo: a fresh router sees clean traffic, then messy traffic
    fresh = bandit.ThompsonRouter(seed=config.SEED + 3)
    rng = np.random.default_rng(config.SEED)
    oc, on = rng.permutation(len(ctx_c)), rng.permutation(len(ctx_n))
    drift = bandit.simulate_drift(
        fresh, np.concatenate([ctx_c[oc], ctx_n[on]]), np.concatenate([ok_c[oc], ok_n[on]]),
        ["clean"] * len(oc) + ["messy"] * len(on))

    results["router"] = {
        "primary_model": config.PRIMARY_MODEL,
        "human_review_cost": config.HUMAN_REVIEW_COST,
        "router_typo_rate": config.ROUTER_NOISE,
        "threshold_tuned_on_val": best_t,
        "test_clean": policies(ctx_tc, conf_tc, ok_tc),
        "test_messy": policies(ctx_tn, conf_tn, ok_tn),
        "online_learning_on_val": {"thompson": {k: v for k, v in learn_ts.items() if k != "curve"},
                                   "epsilon_greedy": {k: v for k, v in learn_eg.items() if k != "curve"}},
        "learning_curve_thompson": learn_ts["curve"],
        "learned_policy": ts.policy_table(),
        "drift_demo": drift,
        "confidence_share_test_clean": {bandit.BUCKET_NAMES[c]: round(float((ctx_tc == c).mean()), 4) for c in range(5)},
        "confidence_share_test_messy": {bandit.BUCKET_NAMES[c]: round(float((ctx_tn == c).mean()), 4) for c in range(5)},
    }
    # (d) REALITY CHECK: 54 tickets I wrote by hand in everyday language
    #     (2 per intent, not from Bitext). Out-of-distribution on purpose.
    hw = pd.read_csv(config.ROOT / "eval" / "handwritten_tickets.csv")
    hw_X = [data.clean_text(t) for t in hw.text]
    hw_scores = {"baseline_tfidf_lr": fast.predict_proba(hw_X), "neural_fasttext": neural.predict_proba(hw_X)}
    hw_scores["ensemble"] = (hw_scores["baseline_tfidf_lr"] + hw_scores["neural_fasttext"]) / 2
    hw_acc = {}
    for name, pr in hw_scores.items():
        pred = neural.classes_[pr.argmax(1)]
        hw_acc[name] = {"accuracy": round(float((pred == hw.intent.values).mean()), 4),
                        "accuracy_95ci": evaluate.bootstrap_ci(hw.intent.values, pred, "accuracy"),
                        "mean_conf_when_wrong": round(float(pr.max(1)[pred != hw.intent.values].mean()), 4)}
    hw_proba = hw_scores[config.PRIMARY_MODEL]
    hw_pred = neural.classes_[hw_proba.argmax(1)]
    hw_conf = hw_proba.max(1)
    hw_ok = hw_pred == hw.intent.values
    hw_human = np.array([ts.best_arm(bandit.context_of(c)) == 1 for c in hw_conf])
    results["handwritten"] = {
        "n": int(len(hw)),
        "by_model": hw_acc,
        "primary_model": config.PRIMARY_MODEL,
        "router": bandit.evaluate_policy(hw_human, hw_ok),
        "wrong_predictions_caught_by_router": int((~hw_ok & hw_human).sum()),
        "wrong_predictions_total": int((~hw_ok).sum()),
        "mean_confidence_right": round(float(hw_conf[hw_ok].mean()), 4),
        "mean_confidence_wrong": round(float(hw_conf[~hw_ok].mean()), 4) if (~hw_ok).any() else None,
        "errors": [{"text": t, "true": a, "predicted": b, "confidence": round(float(c), 3), "router": "human" if h else "auto"}
                   for t, a, b, c, h, ok in zip(hw.text, hw.intent, hw_pred, hw_conf, hw_human, hw_ok) if not ok],
    }
    print("      handwritten:", {k: v for k, v in results["handwritten"].items() if k != "errors"})
    # files the live service needs (so it runs without the raw data or the big SQLite file)
    train[["clean_text", "response", "intent", "category"]].to_csv(
        config.ARTIFACTS / "knowledge_base.csv.gz", index=False, compression="gzip")
    with open(config.ARTIFACTS / "reference.json", "w") as f:   # monitoring baseline = clean validation traffic
        json.dump({"confidence_shares": [round(float((ctx_c == k).mean()), 4) for k in range(5)]}, f)
    np.save(config.ARTIFACTS / "router_alpha.npy", ts.alpha)
    np.save(config.ARTIFACTS / "router_beta.npy", ts.beta)
    for split_name in ["test_clean", "test_messy"]:
        print("      --", split_name)
        for k, v in results["router"][split_name].items():
            print(f"      {k:18s} {v}")
    print("      learned policy:", ts.policy_table())

    # 9. SQL analytics ---------------------------------------------------------
    print("[9/9] Running SQL analytics")
    sql = db.run_sql_file(conn, config.ROOT / "sql" / "analytics.sql")
    results["sql"] = {name: frame.to_dict(orient="records") for name, frame in sql.items()}
    conn.close()

    results["runtime_seconds"] = round(time.time() - t0, 1)
    with open(config.ARTIFACTS / "results.json", "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"Done in {results['runtime_seconds']}s -> artifacts/results.json")


if __name__ == "__main__":
    main()
