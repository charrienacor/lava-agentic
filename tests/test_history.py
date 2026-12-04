"""ConversationHistory: the dialogue that survives turns (and restarts)."""

from __future__ import annotations

import unittest

from lava.history import ConversationHistory


class HistoryTest(unittest.TestCase):
    def setUp(self):
        import tempfile
        from pathlib import Path
        self.tmp = tempfile.mkdtemp()
        self.dir = Path(self.tmp) / "history"

    def test_add_and_recent(self):
        h = ConversationHistory(self.dir)
        h.add_user("what is the revenue?", "c1")
        h.add_assistant("It is 42 dollars. [1]", "c1")
        turns = h.recent("c1")
        self.assertEqual(len(turns), 2)
        self.assertEqual(turns[0]["role"], "user")
        self.assertEqual(turns[0]["text"], "what is the revenue?")
        self.assertEqual(turns[1]["role"], "assistant")

    def test_scopes_are_isolated(self):
        h = ConversationHistory(self.dir)
        h.add_user("one", "c1")
        h.add_user("two", "c2")
        self.assertEqual(len(h.recent("c1")), 1)
        self.assertEqual(h.recent("c1")[0]["text"], "one")
        self.assertEqual(h.recent("c2")[0]["text"], "two")
        self.assertEqual(h.recent("c1", 0), h.recent("c1"))  # n=0: all

    def test_interrupted_marker(self):
        h = ConversationHistory(self.dir)
        h.add_user("run the analysis", "c1")
        h.mark_interrupted("c1")
        turns = h.recent("c1")
        self.assertEqual(turns[1]["role"], "assistant")
        self.assertIn("interrupted", turns[1]["text"])

    def test_capped(self):
        h = ConversationHistory(self.dir, max_turns=5)
        for i in range(9):
            h.add_user(f"q{i}", "c1")
        turns = h.recent("c1")
        self.assertEqual(len(turns), 5)
        self.assertEqual(turns[0]["text"], "q4")     # oldest kept
        self.assertEqual(turns[-1]["text"], "q8")

    def test_entry_cap(self):
        h = ConversationHistory(self.dir)
        h.add_user("x" * 5000, "c1")
        self.assertLessEqual(len(h.recent("c1")[0]["text"]), 2000)

    def test_persists_across_instances(self):
        h = ConversationHistory(self.dir)
        h.add_user("remember this", "c1")
        h.add_assistant("done", "c1")
        h2 = ConversationHistory(self.dir)     # a fresh cache, same disk
        self.assertEqual(len(h2.recent("c1")), 2)
        self.assertEqual(h2.recent("c1")[0]["text"], "remember this")

    def test_purge(self):
        h = ConversationHistory(self.dir)
        h.add_user("gone soon", "c1")
        removed = h.purge("c1")
        self.assertEqual(removed, 1)
        self.assertEqual(h.recent("c1"), [])
        h2 = ConversationHistory(self.dir)     # purge took the file too
        self.assertEqual(h2.recent("c1"), [])


if __name__ == "__main__":
    unittest.main()
