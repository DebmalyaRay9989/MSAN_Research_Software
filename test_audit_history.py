"""Negative controls use in-memory copies, never the archived tables."""
import unittest

from audit_history import decisions, read


class AuditControls(unittest.TestCase):
    def setUp(self):
        self.log = read("6F.6B", "Selections")
        self.rows = read("6F.6B", "Crossfit")

    def test_false_frontier(self):
        self.log.loc[0, "pareto"] = not self.log.loc[0, "pareto"]
        with self.assertRaises(AssertionError):
            decisions(self.log, self.rows)

    def test_changed_fallback_count(self):
        row = self.log[self.log.fallback].iloc[0]
        mask = ((self.rows.model == row.model) & (self.rows.seed == row.seed)
                & (self.rows.fold == row.fold))
        self.rows.loc[mask, "correct"] -= 1
        with self.assertRaises(ValueError):
            decisions(self.log, self.rows)

    def test_duplicate_policy(self):
        self.log.loc[0, "mode"] = self.log.loc[1, "mode"]
        with self.assertRaises(ValueError):
            decisions(self.log, self.rows)
