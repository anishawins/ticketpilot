# Decision log

| # | Decision | Alternatives considered | Why |
|---|---|---|---|
| 1 | Remove exact duplicates **before** splitting | Split first | Duplicates across train/test inflate the test score (leakage). 2,858 removed. |
| 2 | Stratified 70/15/15 split, seed 42 | Random split, k-fold | Every intent keeps its share in each split; seed makes results reproducible. |
| 3 | Keep stop-words and punctuation | Remove them | "not", "no", "!!" change meaning and urgency. TF-IDF already down-weights common words. |
| 4 | Replace `{{slots}}` with one token | Keep slot names | Stops the model memorising template artefacts. |
| 5 | Baseline first: TF-IDF + Logistic Regression | Naive Bayes, SVM, Random Forest | Real probabilities (router needs them), fast, explainable, strong on sparse text. |
| 6 | Tune C on validation only | Tune on test | Tuning on test makes the test score optimistic. |
| 7 | fastText-style network + LR, not BERT, in serving | DistilBERT | **Tested** on a Colab T4: 85.2% vs LR's 87.0% on hand-written tickets, ~170× slower on CPU, more confident when wrong. Re-test with real tickets. |
| 8 | Char 3-grams + hashing trick | Word vocabulary | Robust to typos, no out-of-vocabulary words, no vocabulary to store. |
| 9 | Macro-F1 as the main metric | Accuracy | Every intent counts equally. |
| 10 | Bootstrap CIs + McNemar | Single number, t-test | Shows uncertainty; McNemar is the right paired test for two models on the same tickets. |
| 11 | Typo stress test + hand-written reality check | Trust the 99% benchmark | The data is clean and semi-synthetic; production text is not. |
| 12 | **LR serves live traffic**, not the neural net | Neural (best benchmark), ensemble | On everyday phrasing LR scored 87% vs 67% and was less over-confident when wrong. |
| 13 | Router = contextual bandit (auto vs human) | Fixed threshold, full RL | Learns from feedback without labels, adapts to drift; tickets are independent so full RL is overkill. |
| 14 | Thompson sampling | Epsilon-greedy, UCB | Exploration fades automatically; no epsilon to tune. |
| 15 | Human review cost = 0.2 | Other values | Business dial: auto-send only where the model is >80% likely to be right. |
| 16 | Urgency = business rules | ML model | No urgency labels in the data; rules are honest and auditable. |
| 17 | Min-heap, earliest deadline first | Sorted list, FIFO | O(log n) insert and pop; urgent tickets can't starve behind old easy ones. |
| 18 | LRU cache = hash map + doubly linked list | No cache, unbounded dict | O(1) get/put with bounded memory. |
| 19 | BM25 filtered by predicted intent | Plain BM25, embeddings | 99.7% vs 96.3% correct-intent retrieval; explainable, no GPU. |
| 20 | Retrieval-only replies by default, LLM optional with fallback | Always call an LLM | Free, can't hallucinate, never breaks when an external API is down. |
| 21 | SQLite | PostgreSQL | Zero setup; standard SQL ports to PostgreSQL. |
| 22 | FastAPI + Pydantic | Flask | Automatic validation and `/docs`; models loaded once at startup. |
| 23 | Seed set **before** creating layers | Seed inside training only | Found non-reproducible runs; fixed so every run gives identical numbers. |
| 24 | `POST /feedback` updates the router live, with decay 0.999 | Retrain the router offline only | Closes the RL loop in production; decay lets it adapt to drift |
| 25 | PSI on the confidence distribution for drift | No monitoring; KS test; monitor accuracy only | Labels arrive late; input/confidence shift is visible immediately; PSI has standard alert thresholds |
| 26 | Log every prediction + feedback to SQLite | Logs to stdout only | Queryable audit trail and future training data |
| 27 | Lock around shared state | None | FastAPI runs sync endpoints in a thread pool; prevents race conditions |
| 28 | Live state in `artifacts/live/`, separate from trained artifacts | Overwrite trained files | Retraining never clobbers live learning, and vice versa |
