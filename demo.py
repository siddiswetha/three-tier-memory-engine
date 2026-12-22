"""Demo + evaluation. Synthetic planted facts only; no LLM, no API keys.

Run: python3 demo.py
"""
from memory_engine import MemoryEngine

DAY = 86400
T0 = 1_700_000_000.0  # fixed epoch so results are reproducible

# Planted episodes: (content, days_after_T0, importance, confidence)
EPISODES = [
    ("Priya lives in Hyderabad", 0, 0.8, 1.0),
    ("Priya works at CompanyA", 0, 0.8, 1.0),
    ("Priya likes filter coffee", 1, 0.4, 1.0),
    ("Priya prefers remote work", 1, 0.6, 1.0),
    ("Arun lives in Bengaluru", 2, 0.7, 1.0),
    ("Arun works as a data engineer", 2, 0.7, 1.0),
    ("Meera's favorite language is Python", 3, 0.6, 1.0),
    ("Meera lives in Pune", 3, 0.7, 1.0),
    ("Priya likes filter coffee", 5, 0.4, 1.0),          # duplicate -> support
    ("Priya lives in Cleveland", 40, 0.95, 1.0),          # conflict, newer wins
    ("Arun lives in Chennai", 41, 0.3, 0.2),             # conflict, low conf.
    ("The standup moved to 10am", 42, 0.2, 1.0),         # no extractable fact
    ("Old trivia about a printer", 42, 0.1, 1.0),        # decay/forget fodder
]

# (subject, predicate, expected value after consolidation)
FACT_CHECKS = [
    ("Priya", "lives_in", "Cleveland"),      # conflict: newer wins
    ("Priya", "works_at", "CompanyA"),
    ("Priya", "likes", "filter coffee"),
    ("Priya", "prefers", "remote work"),
    ("Arun", "lives_in", "Bengaluru"),       # conflict: low-confidence rejected
    ("Arun", "role", "data engineer"),
    ("Meera", "favorite_language", "Python"),
    ("Meera", "lives_in", "Pune"),
]


def main() -> None:
    eng = MemoryEngine(working_capacity=5, half_life_days=30)
    for content, days, imp, conf in EPISODES:
        eng.observe(content, timestamp=T0 + days * DAY,
                    importance=imp, confidence=conf)
    print(f"episodes stored: {len(eng.episodic)}")
    print(f"working memory (capacity 5): {len(eng.working)} items, "
          f"{eng.working.evicted} evicted")
    print("working buffer:", eng.working.recent())

    stats = eng.consolidate()
    print("\nconsolidation:", stats)
    print("conflicts logged:")
    for c in eng.semantic.conflicts:
        print(f"  {c['key']}: {c['old']!r} vs {c['new']!r} -> {c['winner']!r}")

    print("\nplanted-fact recall after consolidation:")
    correct = 0
    for subject, predicate, expected in FACT_CHECKS:
        got = eng.recall_fact(subject, predicate)
        ok = got == expected
        correct += ok
        print(f"  {subject}.{predicate} = {got!r} (expected {expected!r}) "
              f"{'OK' if ok else 'MISS'}")
    print(f"fact recall: {correct}/{len(FACT_CHECKS)} = "
          f"{correct / len(FACT_CHECKS):.3f}")

    now = T0 + 45 * DAY
    print("\nretrieval for 'where does Priya live' (ranked):")
    for s in eng.retrieve("where does Priya live", now=now, k=3):
        print(f"  score={s.score:.3f} rel={s.relevance:.2f} "
              f"recency={s.recency:.3f} eff_imp={s.effective_importance:.3f} "
              f"| {s.episode.content}")

    # Decay / forgetting far in the future; semantic facts must survive.
    future = T0 + 400 * DAY
    removed = eng.forget(now=future, threshold=0.05)
    print(f"\nforgetting at +400d: pruned {removed} episodes, "
          f"{len(eng.episodic)} remain; semantic facts retained: "
          f"{len(eng.semantic)} (Priya.lives_in={eng.recall_fact('Priya', 'lives_in')!r})")


if __name__ == "__main__":
    main()
