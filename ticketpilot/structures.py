"""
structures.py — two data structures written FROM SCRATCH (the DSA part).

1. MinHeap + SLAQueue: which ticket should an agent pick up next?
   Rule: EARLIEST DEADLINE FIRST. Each ticket gets a deadline
   (arrival time + SLA minutes for its urgency). The heap always gives the
   ticket with the nearest deadline in O(log n).

2. LRUCache: remember the last N triage results so a repeated message
   (customers often re-send the same text) is answered in O(1) without
   running the models again.
"""
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from . import config


# ======================================================== 1. MIN-HEAP
class MinHeap:
    """A binary heap stored in a plain Python list.

    For the item at index i:  parent = (i - 1) // 2,  children = 2i + 1 and 2i + 2.
    Invariant: every parent <= its children, so the smallest item is at index 0.

        push: append at the end, then "sift up"   -> O(log n)
        pop:  move last item to the top, "sift down" -> O(log n)
        peek: look at index 0                      -> O(1)

    Why not a sorted list?  Inserting into a sorted list is O(n).
    Why not re-sort every time?  O(n log n) per ticket. The heap is the right tool.
    """

    def __init__(self):
        self._items = []

    def __len__(self):
        return len(self._items)

    def push(self, item):
        self._items.append(item)
        self._sift_up(len(self._items) - 1)

    def peek(self):
        if not self._items:
            raise IndexError("peek from empty heap")
        return self._items[0]

    def pop(self):
        if not self._items:
            raise IndexError("pop from empty heap")
        top = self._items[0]
        last = self._items.pop()
        if self._items:
            self._items[0] = last
            self._sift_down(0)
        return top

    def _sift_up(self, i):
        while i > 0:
            parent = (i - 1) // 2
            if self._items[i] < self._items[parent]:
                self._items[i], self._items[parent] = self._items[parent], self._items[i]
                i = parent
            else:
                break

    def _sift_down(self, i):
        n = len(self._items)
        while True:
            smallest, left, right = i, 2 * i + 1, 2 * i + 2
            if left < n and self._items[left] < self._items[smallest]:
                smallest = left
            if right < n and self._items[right] < self._items[smallest]:
                smallest = right
            if smallest == i:
                return
            self._items[i], self._items[smallest] = self._items[smallest], self._items[i]
            i = smallest

    def sorted_items(self):
        """Items in priority order WITHOUT destroying the heap (for display)."""
        return sorted(self._items)


def urgency_of(intent: str, text: str) -> str:
    """Business rules: base level from the intent, +1 level if the text
    shows frustration (urgent words, !!!, ALL CAPS)."""
    levels = ["low", "normal", "high", "critical"]
    if intent in config.CRITICAL_INTENTS:
        level = 3
    elif intent in config.HIGH_INTENTS:
        level = 2
    elif intent in config.LOW_INTENTS:
        level = 0
    else:
        level = 1
    lowered = text.lower()
    letters = [c for c in text if c.isalpha()]
    shouting = len(letters) >= 10 and sum(c.isupper() for c in letters) / len(letters) > 0.6
    if any(w in lowered for w in config.URGENCY_WORDS) or "!!" in text or shouting:
        level = min(level + 1, 3)
    return levels[level]


@dataclass(order=True)
class QueuedTicket:
    # order=True makes dataclasses compare by these fields IN ORDER:
    # earliest deadline first, then first-come-first-served as a tie-breaker.
    deadline: datetime
    seq: int
    ticket_id: str = field(compare=False)
    text: str = field(compare=False)
    intent: str = field(compare=False)
    urgency: str = field(compare=False)


class SLAQueue:
    def __init__(self):
        self.heap = MinHeap()
        self._seq = 0

    def add(self, ticket_id, text, intent, urgency, now=None) -> QueuedTicket:
        now = now or datetime.now()
        deadline = now + timedelta(minutes=config.SLA_MINUTES[urgency])
        self._seq += 1
        item = QueuedTicket(deadline, self._seq, ticket_id, text, intent, urgency)
        self.heap.push(item)
        return item

    def next(self) -> QueuedTicket:
        return self.heap.pop()

    def __len__(self):
        return len(self.heap)

    def snapshot(self):
        return self.heap.sorted_items()


# ======================================================== 2. LRU CACHE
class _Node:
    __slots__ = ("key", "value", "prev", "next")

    def __init__(self, key=None, value=None):
        self.key, self.value, self.prev, self.next = key, value, None, None


class LRUCache:
    """Least-Recently-Used cache = HASH MAP + DOUBLY LINKED LIST.

    * dict: key -> node, so finding an entry is O(1)
    * linked list keeps usage order: most recent right after `head`,
      least recent right before `tail`. Moving or removing a node is O(1)
      because each node knows its neighbours.
    When full, evict the node before `tail` (the least recently used).
    """

    def __init__(self, capacity: int = 1024):
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self.map = {}
        self.head, self.tail = _Node(), _Node()       # sentinels: no edge cases
        self.head.next, self.tail.prev = self.tail, self.head
        self.hits = self.misses = 0

    def _unlink(self, node):
        node.prev.next, node.next.prev = node.next, node.prev

    def _push_front(self, node):
        node.prev, node.next = self.head, self.head.next
        self.head.next.prev = node
        self.head.next = node

    def get(self, key):
        node = self.map.get(key)
        if node is None:
            self.misses += 1
            return None
        self.hits += 1
        self._unlink(node)
        self._push_front(node)            # mark as most recently used
        return node.value

    def put(self, key, value):
        if key in self.map:
            node = self.map[key]
            node.value = value
            self._unlink(node)
            self._push_front(node)
            return
        if len(self.map) >= self.capacity:
            lru = self.tail.prev          # least recently used
            self._unlink(lru)
            del self.map[lru.key]
        node = _Node(key, value)
        self.map[key] = node
        self._push_front(node)

    def __len__(self):
        return len(self.map)

    def __contains__(self, key):
        return key in self.map
