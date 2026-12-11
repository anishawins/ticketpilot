"""
noise.py — inject realistic typos for the ROBUSTNESS STRESS TEST.

Why?  The Bitext data is clean and semi-synthetic, so both models score ~99%.
Real customers type fast on phones. This test asks: "what happens to each
model when 10%, 20%, 30% of words contain a typo?"

Each corrupted word gets ONE random edit, the four classic keyboard errors:
    delete a letter     refund -> refnd
    swap two letters    refund -> rfeund
    replace a letter    refund -> refunf
    insert a letter     refund -> refuund
"""
import random
import string


def typo(word: str, rng: random.Random) -> str:
    if len(word) < 3 or not word.isalpha():
        return word                       # leave tiny words and numbers alone
    i = rng.randrange(len(word))
    kind = rng.choice(["delete", "swap", "replace", "insert"])
    if kind == "delete":
        return word[:i] + word[i + 1:]
    if kind == "swap" and i < len(word) - 1:
        return word[:i] + word[i + 1] + word[i] + word[i + 2:]
    if kind == "insert":
        return word[:i] + rng.choice(string.ascii_lowercase) + word[i:]
    return word[:i] + rng.choice(string.ascii_lowercase) + word[i + 1:]


def corrupt(text: str, rate: float, seed: int) -> str:
    """Give each word a `rate` chance of one typo. Seeded -> reproducible."""
    rng = random.Random(seed)
    return " ".join(typo(w, rng) if rng.random() < rate else w for w in text.split())


def corrupt_all(texts, rate: float, seed: int = 0) -> list[str]:
    return [corrupt(t, rate, seed + i) for i, t in enumerate(texts)]
