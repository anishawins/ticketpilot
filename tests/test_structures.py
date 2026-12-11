"""Tests for the hand-written data structures (heap, SLA queue, LRU cache)."""
import heapq
import random
from datetime import datetime

import pytest

from ticketpilot.structures import LRUCache, MinHeap, SLAQueue, urgency_of


def test_heap_pops_in_sorted_order():
    nums = random.Random(0).sample(range(10_000), 500)
    h = MinHeap()
    for n in nums:
        h.push(n)
    assert [h.pop() for _ in range(len(nums))] == sorted(nums)


def test_heap_matches_python_heapq_on_random_operations():
    rng, mine, ref = random.Random(1), MinHeap(), []
    for _ in range(2000):
        if ref and rng.random() < 0.4:
            assert mine.pop() == heapq.heappop(ref)
        else:
            x = rng.randint(0, 100)
            mine.push(x)
            heapq.heappush(ref, x)
        assert len(mine) == len(ref)


def test_heap_empty_raises():
    with pytest.raises(IndexError):
        MinHeap().pop()


def test_sla_queue_is_earliest_deadline_first():
    q, now = SLAQueue(), datetime(2026, 12, 11, 9, 0)
    q.add("a", "newsletter", "newsletter_subscription", "low", now)       # +24h
    q.add("b", "charged twice", "payment_issue", "critical", now)          # +15min
    q.add("c", "cancel", "cancel_order", "high", now)                      # +60min
    assert [q.next().ticket_id for _ in range(3)] == ["b", "c", "a"]


def test_sla_queue_ties_are_first_come_first_served():
    q, now = SLAQueue(), datetime(2026, 12, 11, 9, 0)
    for tid in ["x", "y", "z"]:
        q.add(tid, "t", "track_order", "normal", now)
    assert [q.next().ticket_id for _ in range(3)] == ["x", "y", "z"]


def test_urgency_rules():
    assert urgency_of("payment_issue", "payment failed") == "critical"
    assert urgency_of("review", "nice store") == "low"
    assert urgency_of("review", "worst store ever!!") == "normal"        # bumped one level
    assert urgency_of("track_order", "WHERE IS MY ORDER") == "high"     # shouting bumps


def test_lru_evicts_least_recently_used():
    c = LRUCache(capacity=2)
    c.put("a", 1)
    c.put("b", 2)
    assert c.get("a") == 1          # 'a' is now most recent
    c.put("c", 3)                   # evicts 'b'
    assert "b" not in c and c.get("a") == 1 and c.get("c") == 3


def test_lru_update_existing_key_and_stats():
    c = LRUCache(capacity=2)
    c.put("a", 1)
    c.put("a", 10)
    assert len(c) == 1 and c.get("a") == 10
    assert c.get("missing") is None
    assert (c.hits, c.misses) == (1, 1)
