import unittest

from memory_engine import MemoryEngine, WorkingMemory

DAY = 86400
T0 = 1_700_000_000.0


class TestWorkingMemory(unittest.TestCase):
    def test_capacity_eviction(self):
        wm = WorkingMemory(capacity=3)
        for i in range(5):
            wm.add(f"item{i}")
        self.assertEqual(wm.recent(), ["item2", "item3", "item4"])
        self.assertEqual(wm.evicted, 2)

    def test_invalid_capacity(self):
        with self.assertRaises(ValueError):
            WorkingMemory(capacity=0)


class TestSemanticConsolidation(unittest.TestCase):
    def setUp(self):
        self.eng = MemoryEngine()

    def test_fact_extraction_and_recall(self):
        self.eng.observe("Priya lives in Hyderabad", timestamp=T0)
        self.eng.observe("Priya works at CompanyA", timestamp=T0)
        stats = self.eng.consolidate()
        self.assertEqual(stats["facts"], 2)
        self.assertEqual(self.eng.recall_fact("Priya", "lives_in"), "Hyderabad")
        self.assertEqual(self.eng.recall_fact("Priya", "works_at"), "CompanyA")

    def test_duplicate_increments_support(self):
        self.eng.observe("Priya likes filter coffee", timestamp=T0)
        self.eng.observe("Priya likes filter coffee", timestamp=T0 + DAY)
        stats = self.eng.consolidate()
        self.assertEqual(stats["duplicate"], 1)
        self.assertEqual(self.eng.semantic.get("Priya", "likes").support, 2)

    def test_conflict_newer_wins(self):
        self.eng.observe("Priya lives in Hyderabad", timestamp=T0)
        self.eng.observe("Priya lives in Cleveland", timestamp=T0 + 40 * DAY)
        self.eng.consolidate()
        self.assertEqual(self.eng.recall_fact("Priya", "lives_in"), "Cleveland")
        self.assertEqual(len(self.eng.semantic.conflicts), 1)

    def test_conflict_low_confidence_rejected(self):
        self.eng.observe("Arun lives in Bengaluru", timestamp=T0, confidence=1.0)
        self.eng.observe("Arun lives in Chennai", timestamp=T0 + DAY, confidence=0.2)
        stats = self.eng.consolidate()
        self.assertEqual(stats["rejected"], 1)
        self.assertEqual(self.eng.recall_fact("Arun", "lives_in"), "Bengaluru")

    def test_unextractable_episode_yields_no_fact(self):
        self.eng.observe("The standup moved to 10am", timestamp=T0)
        stats = self.eng.consolidate()
        self.assertEqual(stats["facts_extracted"], 0)


class TestRetrievalAndDecay(unittest.TestCase):
    def test_retrieval_ranks_relevant_recent_first(self):
        eng = MemoryEngine()
        eng.observe("Priya lives in Hyderabad", timestamp=T0, importance=0.8)
        eng.observe("Priya lives in Cleveland", timestamp=T0 + 40 * DAY, importance=0.8)
        eng.observe("Arun likes cricket", timestamp=T0 + 40 * DAY, importance=0.5)
        top = eng.retrieve("where does Priya live", now=T0 + 41 * DAY, k=1)[0]
        self.assertEqual(top.episode.content, "Priya lives in Cleveland")

    def test_decay_halves_at_half_life(self):
        eng = MemoryEngine(half_life_days=30)
        ep = eng.observe("x", timestamp=T0, importance=0.8)
        self.assertAlmostEqual(
            eng.decayed_importance(ep, T0 + 30 * DAY), 0.4, places=6)

    def test_forget_prunes_low_importance_keeps_facts(self):
        eng = MemoryEngine(half_life_days=30)
        eng.observe("Priya lives in Hyderabad", timestamp=T0, importance=0.95)
        eng.observe("old trivia", timestamp=T0, importance=0.1)
        eng.consolidate()
        removed = eng.forget(now=T0 + 400 * DAY, threshold=0.05)
        self.assertEqual(removed, 1)  # protected high-importance episode stays
        self.assertEqual(eng.recall_fact("Priya", "lives_in"), "Hyderabad")


if __name__ == "__main__":
    unittest.main()
