"""
config.py — every setting in ONE place.

Why a config file? So nothing is "magic" and hidden inside the code.
If an interviewer asks "what's your test split?" or "what seed did you use?",
the answer lives here.
"""
from pathlib import Path

# ---------- Paths ----------
ROOT = Path(__file__).resolve().parent.parent          # the repo folder
DATA_DIR = ROOT / "data"
ARTIFACTS = ROOT / "artifacts"                          # trained models + results
RAW_CSV = DATA_DIR / "bitext_customer_support.csv"     # downloaded dataset
DB_PATH = ARTIFACTS / "tickets.db"                      # SQLite database

# ---------- Reproducibility ----------
SEED = 42            # same seed -> same split -> same numbers every run

# ---------- Data split ----------
TEST_SIZE = 0.15     # 15% test  (touched ONCE, at the very end)
VAL_SIZE = 0.15      # 15% validation (used for tuning / early stopping)
                     # -> 70% train

# ---------- Neural model ----------
EMBED_DIM = 48
HASH_BUCKETS = 2 ** 17   # 131,072 slots for the hashing trick
EPOCHS = 8
BATCH_SIZE = 256
LEARNING_RATE = 5e-3
PATIENCE = 2             # early stopping: stop if val doesn't improve for 2 epochs

# ---------- Statistics ----------
N_BOOTSTRAP = 1000       # resamples for confidence intervals
CALIBRATION_BINS = 10

# ---------- Which model serves live traffic ----------
# Chosen on the hand-written reality check (eval/handwritten_tickets.csv):
# the neural net wins on Bitext-style text and typos, but on everyday phrasing
# Logistic Regression generalised far better (87% vs 67%) and was less
# over-confident when wrong. Real customer language matters most -> LR serves.
PRIMARY_MODEL = "baseline_tfidf_lr"      # or "neural_fasttext"

# ---------- Router (bandit) ----------
# Reward of an automatic answer = 1 if right, 0 if wrong.
# Reward of sending to a human  = 1 - HUMAN_REVIEW_COST (always right, costs agent time).
# 0.2 means "one human review costs a fifth of the damage of a wrong automatic reply".
# => the router should auto-send only where the model is >80% likely to be right.
# This is a BUSINESS dial: a bank might set it low (be careful), a shop higher.
HUMAN_REVIEW_COST = 0.2

# Live feedback: each agent correction multiplies old evidence by this, so the
# router "forgets" with a half-life of ~700 feedbacks and keeps adapting to drift.
ROUTER_DECAY = 0.999

# Where the LIVE service writes its logs and its updated router (separate from
# the trained artifacts, so retraining never overwrites live state by accident).
LIVE_DIR = ARTIFACTS / "live"

# ---------- Robustness stress test ----------
NOISE_LEVELS = [0.0, 0.1, 0.2, 0.3]   # share of words that get one typo
ROUTER_NOISE = 0.3                     # "messy traffic" used to test the router

# ---------- SLA (service-level agreement) in minutes ----------
SLA_MINUTES = {"critical": 15, "high": 60, "normal": 240, "low": 1440}

# Intents that hurt the customer (or the business) most if ignored.
# This is a BUSINESS RULE, not something learned: the dataset has no urgency label.
CRITICAL_INTENTS = {"payment_issue"}                      # money already lost
HIGH_INTENTS = {"cancel_order", "get_refund", "track_refund", "complaint",
                "delete_account", "recover_password", "registration_problems",
                "contact_human_agent"}                    # customer blocked or upset
LOW_INTENTS = {"review", "newsletter_subscription", "check_payment_methods",
               "check_cancellation_fee", "delivery_options", "check_refund_policy"}
# every other intent -> "normal"

# Words that signal frustration / urgency in the text itself.
URGENCY_WORDS = {"urgent", "asap", "immediately", "right now", "angry", "furious",
                 "unacceptable", "worst", "fraud", "scam", "stolen", "charged twice",
                 "still waiting", "lawyer", "terrible", "ridiculous"}

# Values used to fill {{placeholders}} in drafted replies (a fake company profile).
COMPANY_PROFILE = {
    "Customer Support Phone Number": "1800-123-4567",
    "Customer Support Hours": "9 AM to 9 PM, Monday to Saturday",
    "Website URL": "www.example-store.com",
    "Customer Support Email": "support@example-store.com",
    "Live Chat Support": "the Live Chat button on our website",
}
