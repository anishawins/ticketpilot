"""
neural.py — the STRONG model: a fastText-style neural network in PyTorch.

Idea (from Facebook's fastText paper, 2016):
  1. Break each ticket into pieces: words, word-pairs, and 3-letter chunks
     ("refund" -> "<re", "ref", "efu", "fun", "und", "nd>").
  2. Map every piece to a learned vector (an EMBEDDING).
  3. Average the vectors -> one vector for the whole ticket.
  4. A small feed-forward network turns that vector into intent scores.

Why the 3-letter chunks?  A typo like "refnud" still shares chunks with
"refund", so the model stays robust to messy typing — a word-level model
sees "refnud" as a completely unknown word.

Why not BERT?  BERT needs a GPU to train in reasonable time and is ~1000x
slower per prediction. On short, single-intent tickets a fastText model gets
close to the same accuracy. BERT is the documented upgrade path.
"""
import time
import zlib

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn

from . import config


# ---------------------------------------------------------------- features
def _bucket(piece: str) -> int:
    """The HASHING TRICK: instead of building a vocabulary dictionary, hash
    each piece straight to one of HASH_BUCKETS slots. Unknown words at
    prediction time still land in a slot, so nothing is ever "out of vocabulary".
    crc32 is used (not Python's hash()) because it gives the same number on
    every run and every machine."""
    return zlib.crc32(piece.encode("utf-8")) % config.HASH_BUCKETS


def text_to_ids(text: str) -> list[int]:
    words = text.split()
    pieces = list(words)                                              # unigrams
    pieces += [f"{a}_{b}" for a, b in zip(words, words[1:])]          # bigrams
    for w in words:                                                   # char 3-grams
        w = f"<{w}>"
        pieces += [w[i:i + 3] for i in range(len(w) - 2)]
    return [_bucket(p) for p in pieces] or [0]


# ---------------------------------------------------------------- model
class FastTextClassifier(nn.Module):
    def __init__(self, n_classes: int, dim: int = config.EMBED_DIM, hidden: int = 128):
        super().__init__()
        # EmbeddingBag = embedding lookup + average, in one fast operation
        self.embed = nn.EmbeddingBag(config.HASH_BUCKETS, dim, mode="mean")
        self.net = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.ReLU(),                 # non-linearity: lets the net learn combinations
            nn.Dropout(0.3),           # randomly zero 30% of units in training -> less overfitting
            nn.Linear(hidden, n_classes),
        )

    def forward(self, flat_ids, offsets):
        return self.net(self.embed(flat_ids, offsets))   # raw scores = "logits"


def _batch(id_lists):
    """EmbeddingBag takes one long list of ids + where each ticket starts."""
    lengths = [len(x) for x in id_lists]
    offsets = torch.tensor([0] + list(np.cumsum(lengths[:-1])), dtype=torch.long)
    flat = torch.tensor([i for ids in id_lists for i in ids], dtype=torch.long)
    return flat, offsets


class NeuralIntentModel:
    """A small wrapper so the neural model has the same .predict_proba()
    interface as the scikit-learn model."""

    def __init__(self, classes):
        self.classes_ = np.array(sorted(classes))
        self.index = {c: i for i, c in enumerate(self.classes_)}
        torch.manual_seed(config.SEED)        # seed BEFORE creating the layers -> same starting weights every run
        self.model = FastTextClassifier(len(self.classes_))
        self.history = []

    def fit(self, X_train, y_train, X_val, y_val, log=print):
        torch.manual_seed(config.SEED)
        rng = np.random.default_rng(config.SEED)
        train_ids = [text_to_ids(t) for t in X_train]
        y = torch.tensor([self.index[c] for c in y_train])
        opt = torch.optim.Adam(self.model.parameters(), lr=config.LEARNING_RATE)
        loss_fn = nn.CrossEntropyLoss()     # softmax + negative log-likelihood

        best_f1, best_state, bad_epochs = -1.0, None, 0
        for epoch in range(1, config.EPOCHS + 1):
            self.model.train()
            order = rng.permutation(len(train_ids))           # shuffle every epoch
            total = 0.0
            for start in range(0, len(order), config.BATCH_SIZE):
                idx = order[start:start + config.BATCH_SIZE]
                flat, offsets = _batch([train_ids[i] for i in idx])
                opt.zero_grad()                                # 1. clear old gradients
                loss = loss_fn(self.model(flat, offsets), y[idx])   # 2. forward pass
                loss.backward()                                # 3. backprop: compute gradients
                opt.step()                                     # 4. update the weights
                total += loss.item() * len(idx)

            val_f1 = f1_score(y_val, self.predict(X_val), average="macro")
            self.history.append({"epoch": epoch, "train_loss": round(total / len(order), 4),
                                 "val_macro_f1": round(float(val_f1), 4)})
            log(f"  epoch {epoch}: loss={total / len(order):.4f} val_macro_f1={val_f1:.4f}")

            # EARLY STOPPING: keep the best epoch, stop when val stops improving
            if val_f1 > best_f1:
                best_f1, bad_epochs = val_f1, 0
                best_state = {k: v.clone() for k, v in self.model.state_dict().items()}
            else:
                bad_epochs += 1
                if bad_epochs >= config.PATIENCE:
                    log(f"  early stop at epoch {epoch}")
                    break
        self.model.load_state_dict(best_state)
        return self

    @torch.no_grad()
    def predict_proba(self, texts):
        self.model.eval()                                      # turns dropout OFF
        out = []
        texts = list(texts)
        for start in range(0, len(texts), 2048):
            flat, offsets = _batch([text_to_ids(t) for t in texts[start:start + 2048]])
            out.append(torch.softmax(self.model(flat, offsets), dim=1).numpy())
        return np.vstack(out)

    def predict(self, texts):
        return self.classes_[self.predict_proba(texts).argmax(axis=1)]

    def latency_ms(self, texts, repeats=3) -> float:
        sample = list(texts[:300])
        best = np.inf
        for _ in range(repeats):
            start = time.perf_counter()
            for t in sample:
                self.predict_proba([t])
            best = min(best, (time.perf_counter() - start) / len(sample) * 1000)
        return float(best)

    def save(self, path=config.ARTIFACTS / "neural.pt"):
        torch.save({"classes": list(self.classes_), "state": self.model.state_dict(),
                    "history": self.history}, path)

    @classmethod
    def load(cls, path=config.ARTIFACTS / "neural.pt"):
        ckpt = torch.load(path, weights_only=False)
        obj = cls(ckpt["classes"])
        obj.model.load_state_dict(ckpt["state"])
        obj.history = ckpt["history"]
        obj.model.eval()
        return obj
