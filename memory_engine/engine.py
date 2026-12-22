"""Three-tier memory engine (stdlib only, synthetic/personal project).

Tiers:
  1. Working memory  - bounded in-session buffer (FIFO eviction).
  2. Episodic memory - timestamped events persisted in SQLite.
  3. Semantic memory - consolidated facts extracted from episodes,
     with deduplication and conflict handling (newer, higher-confidence
     facts win; conflicts are logged, never silently dropped).

Retrieval ranks episodes by relevance + recency + importance.
Decay lowers effective importance over time; pruning forgets episodes
whose decayed importance falls below a threshold (semantic facts and
high-importance episodes are retained).

No LLM is used: fact extraction is explicit pattern matching, clearly
labelled as such. This is a measured personal project, not production.
"""
from __future__ import annotations

import math
import re
import sqlite3
import time
from collections import deque
from dataclasses import dataclass, field

STOP = {"the", "a", "an", "is", "are", "was", "were", "to", "of", "in",
        "on", "and", "or", "what", "where", "who", "does", "do", "did"}


def tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP}


# ---------------------------------------------------------------- tier 1
class WorkingMemory:
    """Bounded session buffer; oldest items are evicted first."""

    def __init__(self, capacity: int = 8):
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        self.capacity = capacity
        self._buf: deque[str] = deque(maxlen=capacity)
        self.evicted = 0

    def add(self, item: str) -> None:
        if len(self._buf) == self.capacity:
            self.evicted += 1
        self._buf.append(item)

    def recent(self, n: int | None = None) -> list[str]:
        items = list(self._buf)
        return items if n is None else items[-n:]

    def __len__(self) -> int:
        return len(self._buf)


# ---------------------------------------------------------------- tier 2
@dataclass
class Episode:
    content: str
    timestamp: float
    importance: float = 0.5          # 0..1, set by caller
    confidence: float = 1.0          # 0..1, used in conflict resolution
    id: int | None = None


class EpisodicMemory:
    """Timestamped events in SQLite (in-memory by default)."""

    def __init__(self, path: str = ":memory:"):
        self.db = sqlite3.connect(path)
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS episodes ("
            "id INTEGER PRIMARY KEY, content TEXT, ts REAL,"
            " importance REAL, confidence REAL)")
        self.db.commit()

    def add(self, ep: Episode) -> int:
        cur = self.db.execute(
            "INSERT INTO episodes(content, ts, importance, confidence)"
            " VALUES (?,?,?,?)",
            (ep.content, ep.timestamp, ep.importance, ep.confidence))
        self.db.commit()
        ep.id = cur.lastrowid
        return ep.id

    def all(self) -> list[Episode]:
        rows = self.db.execute(
            "SELECT id, content, ts, importance, confidence"
            " FROM episodes ORDER BY ts, id").fetchall()
        return [Episode(content=r[1], timestamp=r[2], importance=r[3],
                        confidence=r[4], id=r[0]) for r in rows]

    def delete(self, ep_id: int) -> None:
        self.db.execute("DELETE FROM episodes WHERE id=?", (ep_id,))
        self.db.commit()

    def __len__(self) -> int:
        return self.db.execute("SELECT COUNT(*) FROM episodes").fetchone()[0]


# ---------------------------------------------------------------- tier 3
@dataclass
class Fact:
    subject: str
    predicate: str
    value: str
    timestamp: float
    confidence: float = 1.0
    support: int = 1                 # episodes agreeing with this fact

    @property
    def key(self) -> tuple[str, str]:
        return (self.subject.lower(), self.predicate.lower())


# Explicit extraction patterns (no LLM). Each maps to a predicate.
_PATTERNS = [
    (re.compile(r"^(.+?) lives in (.+)$", re.I), "lives_in"),
    (re.compile(r"^(.+?) works at (.+)$", re.I), "works_at"),
    (re.compile(r"^(.+?) works as (?:a |an )?(.+)$", re.I), "role"),
    (re.compile(r"^(.+?) likes (.+)$", re.I), "likes"),
    (re.compile(r"^(.+?) prefers (.+)$", re.I), "prefers"),
    (re.compile(r"^(.+?)'s favorite (.+?) is (.+)$", re.I), None),  # special
    (re.compile(r"^(.+?) is (?:a |an )?(.+)$", re.I), "is"),
]


def extract_facts(ep: Episode) -> list[Fact]:
    text = ep.content.strip().rstrip(".")
    for pat, predicate in _PATTERNS:
        m = pat.match(text)
        if not m:
            continue
        if predicate is None:  # "X's favorite Y is Z"
            return [Fact(m.group(1).strip(), f"favorite_{m.group(2).strip().lower()}",
                         m.group(3).strip(), ep.timestamp, ep.confidence)]
        return [Fact(m.group(1).strip(), predicate, m.group(2).strip(),
                     ep.timestamp, ep.confidence)]
    return []


class SemanticMemory:
    """Consolidated facts with dedup + conflict handling."""

    def __init__(self):
        self.facts: dict[tuple[str, str], Fact] = {}
        self.conflicts: list[dict] = []

    def upsert(self, fact: Fact) -> str:
        """Returns 'new', 'duplicate', 'updated' or 'rejected'."""
        existing = self.facts.get(fact.key)
        if existing is None:
            self.facts[fact.key] = fact
            return "new"
        if existing.value.lower() == fact.value.lower():
            existing.support += 1
            existing.timestamp = max(existing.timestamp, fact.timestamp)
            return "duplicate"
        # Conflict: newer wins, unless it is much less confident.
        newer_wins = fact.timestamp > existing.timestamp and \
            fact.confidence >= existing.confidence - 0.3
        self.conflicts.append({
            "key": fact.key, "old": existing.value, "new": fact.value,
            "winner": fact.value if newer_wins else existing.value})
        if newer_wins:
            fact.support = 1
            self.facts[fact.key] = fact
            return "updated"
        return "rejected"

    def get(self, subject: str, predicate: str) -> Fact | None:
        return self.facts.get((subject.lower(), predicate.lower()))

    def __len__(self) -> int:
        return len(self.facts)


# ---------------------------------------------------------------- engine
@dataclass
class ScoredEpisode:
    episode: Episode
    score: float
    relevance: float
    recency: float
    effective_importance: float


class MemoryEngine:
    def __init__(self, working_capacity: int = 8, db_path: str = ":memory:",
                 half_life_days: float = 30.0):
        self.working = WorkingMemory(working_capacity)
        self.episodic = EpisodicMemory(db_path)
        self.semantic = SemanticMemory()
        self.half_life_days = half_life_days

    # -- write path
    def observe(self, content: str, timestamp: float | None = None,
                importance: float = 0.5, confidence: float = 1.0) -> Episode:
        ts = time.time() if timestamp is None else timestamp
        ep = Episode(content, ts, importance, confidence)
        self.working.add(content)
        self.episodic.add(ep)
        return ep

    def consolidate(self) -> dict:
        """Extract facts from all episodes into semantic memory (idempotent
        per call set: support counts reflect this consolidation pass)."""
        self.semantic = SemanticMemory()
        stats = {"new": 0, "duplicate": 0, "updated": 0, "rejected": 0,
                 "episodes": 0, "facts_extracted": 0}
        for ep in self.episodic.all():
            stats["episodes"] += 1
            for fact in extract_facts(ep):
                stats["facts_extracted"] += 1
                stats[self.semantic.upsert(fact)] += 1
        stats["facts"] = len(self.semantic)
        stats["conflicts"] = len(self.semantic.conflicts)
        return stats

    # -- decay / forgetting
    def decayed_importance(self, ep: Episode, now: float) -> float:
        age_days = max(0.0, (now - ep.timestamp) / 86400.0)
        return ep.importance * math.pow(0.5, age_days / self.half_life_days)

    def forget(self, now: float, threshold: float = 0.05,
               protect_importance: float = 0.9) -> int:
        """Prune episodes whose decayed importance is below threshold.
        High-importance episodes and consolidated semantic facts survive."""
        removed = 0
        for ep in self.episodic.all():
            if ep.importance >= protect_importance:
                continue
            if self.decayed_importance(ep, now) < threshold:
                self.episodic.delete(ep.id)
                removed += 1
        return removed

    # -- read path
    def retrieve(self, query: str, now: float | None = None,
                 k: int = 5) -> list[ScoredEpisode]:
        now = time.time() if now is None else now
        q = tokens(query)
        scored = []
        for ep in self.episodic.all():
            overlap = len(q & tokens(ep.content))
            relevance = overlap / len(q) if q else 0.0
            age_days = max(0.0, (now - ep.timestamp) / 86400.0)
            recency = math.pow(0.5, age_days / self.half_life_days)
            eff = self.decayed_importance(ep, now)
            score = 0.5 * relevance + 0.2 * recency + 0.3 * eff
            scored.append(ScoredEpisode(ep, score, relevance, recency, eff))
        scored.sort(key=lambda s: (-s.score, -s.episode.timestamp))
        return scored[:k]

    def recall_fact(self, subject: str, predicate: str) -> str | None:
        fact = self.semantic.get(subject, predicate)
        return fact.value if fact else None
