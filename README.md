# TicketPilot — AI triage for customer-support tickets

TicketPilot reads a customer-support ticket, predicts **what the customer wants** (27 intents), decides **how urgent** it is, drafts a **grounded reply** from past agent answers (RAG), and uses a **reinforcement-learning router** to decide whether the reply can be **sent automatically** or the ticket should go to a **human agent's queue**, which is ordered earliest-deadline-first by a hand-written min-heap.

It is built like a production ML system: a FastAPI REST service, a **live feedback loop** in which agents' corrections update the RL router in real time, **monitoring with PSI drift alerts**, 29 pytest tests, Docker, GitHub Actions CI, reproducible seeds, and robustness testing.

## Results (held-out test set: 3,603 tickets)

| Model | Accuracy | Macro-F1 (95% bootstrap CI) | ECE | Latency / ticket |
|---|---|---|---|---|
| TF-IDF + Logistic Regression | 99.31% | 0.9925 (0.9896 – 0.9953) | 0.029 | 0.34 ms |
| fastText-style network (PyTorch) | 99.75% | 0.9975 (0.9958 – 0.9989) | 0.005 | 0.09 ms |
| Ensemble (average) | 99.81% | 0.9981 (0.9966 – 0.9994) | 0.021 | 0.43 ms |

McNemar's test, LR vs neural: 5 vs 21 disagreements, **p = 0.0025** (the neural model is significantly better on in-distribution text).

**Beyond the benchmark:**

| Check | Logistic Regression | Neural network |
|---|---|---|
| 30% of words with typos (stress test) | 91.8% | **97.6%** |
| 54 hand-written everyday tickets (reality check) | **87.0%** (CI 78–96%) | 66.7% (CI 54–78%) |

**DistilBERT (fine-tuned on a Colab T4, 3 epochs, 131 s; `notebooks/`, `eval/distilbert_results.json`):** 99.81% benchmark, 95.0% at 30% typos, **85.2%** hand-written, 56.8 ms per ticket on CPU (≈170× LR) and more confident when wrong (0.70 vs 0.52). Pre-training closed most of the neural net's generalisation gap but did not beat LR on everyday phrasing, so LR keeps serving.

The neural net wins on Bitext-style text and typos but **over-fits the dataset's phrasing**; on everyday language Logistic Regression generalises far better and is less over-confident when wrong. **LR therefore serves live traffic**, and the router decides when to trust it.

**Automation router (Thompson sampling), on top of LR:**

| Traffic | Always auto: wrong replies / 1,000 | Router: wrong replies / 1,000 | Router: automation rate |
|---|---|---|---|
| Clean test set | 6.94 | **0.56** | 97.7% |
| Messy (30% typos) | 71.6 | **9.4** | 79.6% |
| Hand-written tickets | 129.6 | **18.5** | 51.9% |

On the hand-written tickets the router caught 6 of the 7 wrong predictions and sent them to humans.

Reply drafting: BM25 with the intent filter retrieves an answer of the correct intent **99.7%** of the time (96.3% without the filter).

## Production features

| Feature | Endpoint / file | What it does |
|---|---|---|
| Live learning | `POST /feedback` | An agent confirms or corrects the intent; the router's Beta counts update instantly (with decay, half-life ≈ 700 feedbacks) and are saved to disk |
| Monitoring | `GET /metrics` | Automation rate, latency, intent mix, accuracy on feedback, and drift |
| Drift detection | `monitoring.py` | Population Stability Index of live confidence vs. training reference: < 0.1 stable, 0.1–0.2 watch, > 0.2 **ALERT** |
| Prediction logging | `artifacts/live/live.db` | Every prediction and feedback in SQLite, for audits and retraining |
| Router policy | `GET /router` | Current auto/human decision per confidence bucket |
| Thread safety | `service.py` | One lock guards cache, queue and router (FastAPI serves requests in a thread pool) |

Live demo of monitoring + online learning: `python scripts/simulate_traffic.py` sends 600 normal tickets (PSI 0.0008, **stable**), then 600 tickets with 30% typos (PSI 0.26, **ALERT**), with agent feedback on every ticket.

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# put the Bitext CSV at data/bitext_customer_support.csv  (see "Data")
python -m ticketpilot.pipeline        # trains + evaluates everything (~1 min), writes artifacts/results.json
pytest -q                             # 29 tests
uvicorn ticketpilot.api:app --reload  # http://127.0.0.1:8000 (demo) and /docs (API docs)
```

Docker: `docker build -t ticketpilot . && docker run -p 8000:8000 ticketpilot` (run the pipeline first; the image copies `artifacts/`).

## Deploy (free) on Render

1. Run the pipeline once, then push the repo to GitHub (the trained models in `artifacts/` are committed; the raw data and `tickets.db` are not).
2. On render.com: **New → Web Service →** connect the repo → **Language: Docker** → **Instance type: Free** → Health check path `/health` → **Deploy**.
3. Open the `.onrender.com` URL. The free tier sleeps when idle, so the first request after a while takes ~1 minute.

## Data

[Bitext customer-support dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset): 26,872 tickets, 27 intents, 11 categories, with tags for language variation (colloquial, typos, offensive, …). After removing 2,858 exact duplicates (to prevent train/test leakage): 24,014 tickets, split 70/15/15 stratified by intent.

## Project layout

| Path | Purpose |
|---|---|
| `ticketpilot/config.py` | every setting in one place |
| `ticketpilot/data.py` | load, clean, de-duplicate, stratified split (Pandas/NumPy) |
| `ticketpilot/db.py`, `sql/analytics.sql` | SQLite storage + 6 analytics queries (JOIN, CTE, HAVING, CASE) |
| `ticketpilot/baseline.py` | TF-IDF + Logistic Regression, C tuned on validation |
| `ticketpilot/neural.py` | fastText-style network in PyTorch (hashing trick, char 3-grams, early stopping) |
| `ticketpilot/evaluate.py` | macro-F1, bootstrap CIs, McNemar, calibration (ECE), slice analysis |
| `ticketpilot/noise.py` | typo injection for the robustness stress test |
| `ticketpilot/retriever.py` | BM25 + inverted index from scratch, RAG reply drafting, optional LLM rewrite |
| `ticketpilot/bandit.py` | contextual bandit router: Thompson sampling and epsilon-greedy |
| `ticketpilot/structures.py` | binary min-heap SLA queue + LRU cache (hash map + doubly linked list) |
| `ticketpilot/service.py`, `api.py` | the triage service and FastAPI endpoints |
| `eval/handwritten_tickets.csv` | 54 hand-written out-of-distribution tickets (2 per intent) |
| `ticketpilot/monitoring.py` | prediction/feedback logging, PSI drift detection |
| `scripts/simulate_traffic.py` | live demo: clean then messy traffic, drift alert, online learning |
| `tests/` | 29 unit, reference, behaviour and end-to-end API tests |

## Limitations

The data is semi-synthetic; urgency is rule-based (no urgency labels exist); the router's offline training used simulated feedback (live feedback is supported); the queue and cache are in memory (live router state and logs persist); the hand-written set is small (54) and was used for one decision (which model serves). See `DECISIONS.md`.
