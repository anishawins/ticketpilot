"""
retriever.py — Retrieval-Augmented reply drafting (the GenAI part).

RAG = Retrieval-Augmented Generation:
  1. RETRIEVE the most relevant past answers from a knowledge base.
  2. GENERATE a reply GROUNDED in those answers (not invented from scratch).

Retrieval uses BM25, written from scratch with an INVERTED INDEX.
Generation has two modes:
  * default: take the best retrieved answer and fill its {{placeholders}}
    from the company profile (deterministic, free, can't hallucinate).
  * optional: if ANTHROPIC_API_KEY is set, an LLM rewrites the reply to fit
    the customer's exact message, using ONLY the retrieved answers as context.
"""
import math
import os
import re
from collections import Counter, defaultdict

from . import config

TOKEN = re.compile(r"[a-z0-9]+")
SLOT = re.compile(r"\{\{(.*?)\}\}")


def tokenize(text: str) -> list[str]:
    return TOKEN.findall(text.lower())


class BM25:
    """BM25 ranks documents by how well they match a query.

    score(doc, query) = sum over query words w of
        IDF(w) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * doc_len / avg_len))

      tf   = how often w appears in the doc
      IDF  = rare words ("refund") count more than common ones ("the")
      k1   = tf SATURATION: the 10th "refund" adds much less than the 1st
      b    = length normalisation: long docs don't win just by being long
    """

    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.doc_tokens = [tokenize(d) for d in docs]
        self.doc_len = [len(t) for t in self.doc_tokens]
        self.avg_len = sum(self.doc_len) / max(len(self.doc_len), 1)
        # INVERTED INDEX: word -> {doc_id: count}. A query only touches the
        # docs that contain its words, instead of scanning every document.
        self.index: dict[str, dict[int, int]] = defaultdict(dict)
        for doc_id, toks in enumerate(self.doc_tokens):
            for word, count in Counter(toks).items():
                self.index[word][doc_id] = count
        n = len(docs)
        self.idf = {w: math.log(1 + (n - len(p) + 0.5) / (len(p) + 0.5))
                    for w, p in self.index.items()}

    def search(self, query: str, k: int = 5, allowed: set[int] | None = None):
        scores: dict[int, float] = defaultdict(float)
        for word in set(tokenize(query)):
            for doc_id, tf in self.index.get(word, {}).items():
                if allowed is not None and doc_id not in allowed:
                    continue
                norm = tf + self.k1 * (1 - self.b + self.b * self.doc_len[doc_id] / self.avg_len)
                scores[doc_id] += self.idf[word] * tf * (self.k1 + 1) / norm
        return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:k]


class ReplyDrafter:
    """Knowledge base = (customer question, agent answer, intent) from the TRAIN split."""

    def __init__(self, questions, answers, intents):
        self.questions, self.answers, self.intents = list(questions), list(answers), list(intents)
        self.bm25 = BM25(self.questions)
        self.by_intent = defaultdict(set)
        for i, intent in enumerate(self.intents):
            self.by_intent[intent].add(i)

    def retrieve(self, text: str, intent: str | None = None, k: int = 3):
        """If we know the predicted intent, only search answers for that intent.
        This FILTER is what makes retrieval precise (see results.json)."""
        allowed = self.by_intent.get(intent) if intent else None
        hits = self.bm25.search(text, k=k, allowed=allowed)
        return [{"doc_id": d, "score": round(s, 3), "intent": self.intents[d],
                 "question": self.questions[d], "answer": self.answers[d]} for d, s in hits]

    @staticmethod
    def fill_slots(answer: str) -> str:
        """Replace {{Website URL}} etc. with real values; keep unknown slots
        visible as [Order Number] so a human agent knows to fill them."""
        return SLOT.sub(lambda m: config.COMPANY_PROFILE.get(m.group(1), f"[{m.group(1)}]"), answer)

    def draft(self, text: str, intent: str | None = None) -> dict:
        hits = self.retrieve(text, intent)
        if not hits:
            return {"reply": "Thanks for reaching out! A support agent will get back to you shortly.",
                    "mode": "fallback", "sources": []}
        reply = self.fill_slots(hits[0]["answer"])
        mode = "retrieval"
        if os.getenv("ANTHROPIC_API_KEY"):
            try:
                reply, mode = llm_rewrite(text, [self.fill_slots(h["answer"]) for h in hits]), "llm"
            except Exception:          # network down? never break the API: fall back
                pass
        return {"reply": reply, "mode": mode,
                "sources": [{"doc_id": h["doc_id"], "score": h["score"]} for h in hits]}


def llm_rewrite(customer_message: str, context_answers: list[str]) -> str:
    """Optional LLM step. The prompt GROUNDS the model: it may only use the
    retrieved answers, which keeps it from inventing policies."""
    import httpx
    context = "\n\n---\n\n".join(context_answers)
    prompt = ("You are a customer support agent. Using ONLY the reference answers below, "
              "write a short, friendly reply to the customer. Do not invent policies, "
              "prices or links that are not in the references.\n\n"
              f"Reference answers:\n{context}\n\nCustomer message:\n{customer_message}")
    resp = httpx.post(
        "https://api.anthropic.com/v1/messages",
        headers={"x-api-key": os.environ["ANTHROPIC_API_KEY"],
                 "anthropic-version": "2023-06-01", "content-type": "application/json"},
        json={"model": os.getenv("LLM_MODEL", "claude-haiku-5-5"), "max_tokens": 400,
              "messages": [{"role": "user", "content": prompt}]},
        timeout=20)
    resp.raise_for_status()
    return resp.json()["content"][0]["text"].strip()
