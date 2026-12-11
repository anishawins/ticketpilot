"""
bandit.py — the Reinforcement Learning part: an AUTOMATION ROUTER.

For every ticket TicketPilot must decide:
    arm 0 = "auto":   send the AI's intent + drafted reply automatically
    arm 1 = "human":  put the ticket in the human agents' queue for review

Auto is free but can be wrong (a wrong automatic reply = an annoyed customer).
Human review is always right (the agent's label IS the ground truth) but costs
agent time. The router must LEARN, from feedback, how far it can trust the
model at each confidence level — and keep re-learning if traffic changes
(for example, messier typing).

This is a CONTEXTUAL MULTI-ARMED BANDIT — the simplest form of RL:
  * context = how confident the intent model is (5 buckets)
  * action  = auto or human
  * reward  = auto:  1 if the AI was right, 0 if wrong
              human: 1 - HUMAN_REVIEW_COST   (always right, but costs agent time)
  * each ticket is independent (no long-term consequences), so a bandit is the
    right-sized tool; full multi-step RL (Q-learning, PPO) would be overkill.

Explore vs exploit: two classic strategies are implemented.
  * epsilon-greedy:    explore at random 10% of the time, forever
  * Thompson sampling: keep a Beta distribution over each arm's success rate and
                       act on a random SAMPLE from it; uncertain arms get tried
                       more, and exploration fades automatically as data grows.
"""
import numpy as np

from . import config

BUCKET_EDGES = [0.5, 0.7, 0.85, 0.95]        # -> 5 confidence buckets
BUCKET_NAMES = ["<0.50", "0.50-0.70", "0.70-0.85", "0.85-0.95", ">=0.95"]
ARMS = ["auto", "human"]


def context_of(confidence: float) -> int:
    return int(np.searchsorted(BUCKET_EDGES, confidence, side="right"))


class ThompsonRouter:
    def __init__(self, costs=(0.0, config.HUMAN_REVIEW_COST), n_contexts=5, seed=config.SEED):
        self.costs = np.asarray(costs, dtype=float)        # cost of each arm
        # Beta(1, 1) prior = "no idea, any success rate from 0 to 1 is equally likely"
        self.alpha = np.ones((n_contexts, len(self.costs)))   # 1 + successes
        self.beta = np.ones((n_contexts, len(self.costs)))    # 1 + failures
        self.rng = np.random.default_rng(seed)

    def choose(self, ctx: int) -> int:
        sampled_success = self.rng.beta(self.alpha[ctx], self.beta[ctx])
        return int(np.argmax(sampled_success - self.costs))

    def update(self, ctx: int, arm: int, success: bool, decay: float = 1.0) -> None:
        """decay < 1 slowly FORGETS old evidence in this bucket (shrinks the counts
        back toward the Beta(1, 1) prior) so recent feedback weighs more.
        That's how the router keeps adapting when customer language drifts."""
        if decay < 1.0:
            self.alpha[ctx] = 1 + (self.alpha[ctx] - 1) * decay
            self.beta[ctx] = 1 + (self.beta[ctx] - 1) * decay
        if success:
            self.alpha[ctx, arm] += 1
        else:
            self.beta[ctx, arm] += 1

    def best_arm(self, ctx: int) -> int:
        """Greedy choice using the posterior MEAN — used once learning is frozen."""
        mean = self.alpha[ctx] / (self.alpha[ctx] + self.beta[ctx])
        return int(np.argmax(mean - self.costs))

    def policy_table(self) -> list[dict]:
        mean = self.alpha / (self.alpha + self.beta)
        return [{"confidence_bucket": BUCKET_NAMES[c],
                 "est_auto_accuracy": round(float(mean[c, 0]), 4),
                 "tickets_seen_auto": int(self.alpha[c, 0] + self.beta[c, 0] - 2),
                 "tickets_seen_human": int(self.alpha[c, 1] + self.beta[c, 1] - 2),
                 "decision": ARMS[self.best_arm(c)]} for c in range(len(mean))]


class EpsilonGreedyRouter(ThompsonRouter):
    def __init__(self, *args, epsilon=0.1, **kw):
        super().__init__(*args, **kw)
        self.epsilon = epsilon

    def choose(self, ctx: int) -> int:
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(len(self.costs)))   # explore
        return self.best_arm(ctx)                              # exploit


def simulate(router, contexts, auto_correct, seed=config.SEED) -> dict:
    """Replay a stream of tickets one by one. Offline we know whether the AI was
    right on every ticket, but the router only SEES the outcome of the arm it
    picked — exactly like real bandit feedback (in production the signal is
    'did the agent keep or change the AI's label?')."""
    order = np.random.default_rng(seed).permutation(len(contexts))
    total_reward, n_human, curve = 0.0, 0, []
    for step, i in enumerate(order, 1):
        arm = router.choose(contexts[i])
        success = bool(auto_correct[i]) if arm == 0 else True
        router.update(contexts[i], arm, success)
        total_reward += success - router.costs[arm]
        n_human += arm
        if step % 200 == 0 or step == len(order):
            curve.append({"step": step, "avg_reward": round(total_reward / step, 4)})
    return {"human_rate": round(n_human / len(order), 4),
            "avg_reward": round(total_reward / len(order), 4), "curve": curve}


def evaluate_policy(send_to_human, auto_correct, human_cost=config.HUMAN_REVIEW_COST) -> dict:
    """Score a fixed policy given a boolean 'send to human?' per ticket.
    automation_rate = share of tickets handled with no human at all.
    error_rate      = share of ALL tickets that got a wrong automatic answer."""
    human = np.asarray(send_to_human, dtype=bool)
    auto_correct = np.asarray(auto_correct, dtype=bool)
    wrong_auto = (~human) & (~auto_correct)
    reward = np.where(human, 1 - human_cost, auto_correct.astype(float))
    return {"automation_rate": round(float((~human).mean()), 4),
            "wrong_auto_replies_per_1000": round(float(wrong_auto.mean() * 1000), 2),
            "final_accuracy": round(float(1 - wrong_auto.mean()), 4),
            "avg_reward": round(float(reward.mean()), 4)}


def simulate_drift(router, contexts, auto_correct, phase, window=400) -> list[dict]:
    """Feed tickets IN ORDER (clean traffic first, then messy traffic) and record,
    per window of tickets, how often the router asked for a human.
    Shows the router ADAPTING when the data changes (data drift)."""
    out = []
    for start in range(0, len(contexts), window):
        n_human = n_wrong = 0
        stop = min(start + window, len(contexts))
        for i in range(start, stop):
            arm = router.choose(contexts[i])
            success = bool(auto_correct[i]) if arm == 0 else True
            router.update(contexts[i], arm, success)
            n_human += arm
            n_wrong += (arm == 0 and not success)
        out.append({"tickets_seen": stop, "phase": phase[start],
                    "human_rate": round(n_human / (stop - start), 4),
                    "wrong_auto_per_1000": round(n_wrong / (stop - start) * 1000, 1)})
    return out
