# Three-Tier Memory Engine

A personal, synthetic-data project implementing the three memory tiers an
AI agent needs, in pure Python stdlib (no pip installs, no API keys, no LLM).

## Architecture

| Tier | What it does | Implementation |
|---|---|---|
| 1. Working memory | Bounded in-session buffer, FIFO eviction | `WorkingMemory` (deque, configurable capacity) |
| 2. Episodic memory | Timestamped events with importance + confidence | SQLite via `EpisodicMemory` |
| 3. Semantic memory | Consolidated facts extracted from episodes | `SemanticMemory` + explicit pattern extraction (no LLM) |

- **Consolidation:** episodes like `"Priya lives in Hyderabad"` become
  `(subject, predicate, value)` facts. Duplicates increment a support count.
- **Conflict handling:** a newer fact wins unless it is much less confident
  (confidence drop > 0.3), in which case it is rejected. Every conflict is
  logged with old/new/winner — never silently dropped.
- **Retrieval ranking:** `0.5 * relevance + 0.2 * recency + 0.3 * decayed
  importance`, where recency/importance decay with a 30-day half-life.
- **Decay / forgetting:** `forget()` prunes episodes whose decayed importance
  falls below a threshold; high-importance episodes (>= 0.9) and consolidated
  semantic facts are retained.

## Run

```bash
python3 demo.py                          # demo + evaluation
python3 -m unittest discover -s tests -v # 10 tests
```

## Measured results (from `demo.py`, reproducible — fixed timestamps)

- 13 planted episodes stored; working memory (capacity 5) evicted 8.
- Consolidation: 11 facts extracted -> 8 semantic facts
  (8 new, 1 duplicate, 1 updated, 1 rejected, 2 conflicts logged).
- **Planted-fact recall after consolidation: 8/8 = 1.000**, including both
  conflict cases: newer fact won (`Priya.lives_in`: Hyderabad -> Cleveland)
  and low-confidence fact was rejected (`Arun.lives_in` stayed Bengaluru).
- Retrieval for "where does Priya live" ranked the recent Cleveland episode
  first (score 0.682) over the older Hyderabad one (0.406).
- Forgetting at +400 days pruned 12/13 episodes; the protected
  high-importance episode and all 8 semantic facts survived.
- Tests: **10 passing**.

## Limitations

- Synthetic planted data only; personal project, **not production**.
- Fact extraction is explicit regex patterns for a few sentence shapes
  (`lives in`, `works at`, `likes`, `prefers`, `favorite ... is`, `is`) —
  it is not an LLM extractor and will miss free-form phrasing.
- Relevance is token overlap, not embeddings; no vector search.
- Single-user, single-process; SQLite file path is configurable but there is
  no concurrency, auth, or privacy/erasure workflow beyond episode pruning.

## License

MIT — see `LICENSE`.
