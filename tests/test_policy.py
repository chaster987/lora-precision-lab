import math
import unittest

from lora_precision.policy import choose, shortlist


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.scores = {
            (i, s): float(i) + (100 if s == "q" else 0) for i in (1, 2) for s in ("q", "v")
        }

    def pick(self, n):
        return choose(self.scores, n, blocks=2, sites=("q", "v"))

    def test_each_site_gets_its_own_budget(self):
        self.assertEqual(self.pick(1), {(1, "q"), (1, "v")})
        self.assertEqual(self.pick(2), set(self.scores))
        self.assertEqual(self.pick(0), set())

    def test_ties_resolve_by_block(self):
        self.scores = {key: 1.0 for key in reversed(self.scores)}
        self.assertEqual(self.pick(1), {(1, "q"), (1, "v")})

    def test_missing_or_extra_score(self):
        del self.scores[2, "v"]
        with self.assertRaises(ValueError):
            self.pick(1)
        self.scores[3, "v"] = 1.0
        with self.assertRaises(ValueError):
            self.pick(1)

    def test_nonfinite_and_negative(self):
        for value in (-1, math.nan, math.inf, -math.inf):
            self.scores[1, "q"] = value
            with self.assertRaises(ValueError):
                self.pick(1)

    def test_invalid_quota_or_site(self):
        for n in (-1, 3, 0.5, True):
            with self.assertRaises(ValueError):
                self.pick(n)
        for sites in ((), ("q", "v", "v"), "qv"):
            with self.assertRaises(ValueError):
                choose(self.scores, 1, blocks=2, sites=sites)

    def test_shortlist_freezes_agreements(self):
        masks = [frozenset({(i, "q"), (2, "v")}) for i in (1, 2)]
        pending = {(1, "q"): 0.1, (2, "q"): 0.05}
        self.assertEqual(shortlist(masks, pending, 1), masks[1])
        self.assertEqual(shortlist([masks[0]], {}, 1), masks[0])
        for invalid in ({}, {(2, "q"): 0.0}, {**pending, (1, "v"): 0.0}):
            with self.assertRaises(ValueError):
                shortlist(masks, invalid, 1)
