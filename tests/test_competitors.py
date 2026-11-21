import unittest
from dataclasses import replace

import numpy as np

from core.competitors import history_rules, resolve, validate
from core.simulation import SimInput, simulate


class BidderTests(unittest.TestCase):
    def setUp(self):
        self.project = dict(region="rosenheim", building_type="", value=100000, trades=set(), shares={})
        self.base = SimInput(cost_estimate=100000, n_competitors=2)
        self.rows = validate([dict(name="Müller", region="Rosenheim", markup_shift_pp=-3)])

    def profile(self, rows, project):
        return resolve(rows, project, ["Müller"], .05, .02)

    def test_region(self):
        baseline = simulate(self.base)
        away = self.profile(self.rows, dict(self.project, region="munich"))
        home = self.profile(self.rows, self.project)
        np.testing.assert_array_equal(simulate(replace(self.base, bidders=away)).win_prob, baseline.win_prob)
        result = simulate(replace(self.base, bidders=home))
        self.assertTrue(np.all(result.win_prob <= baseline.win_prob))
        self.assertTrue(np.any(result.win_prob < baseline.win_prob))
        self.assertAlmostEqual(sum(result.loss_shares.values()), 1)

    def test_absent_and_award(self):
        for rule in ("lowest", "second_lowest"):
            result = simulate(replace(self.base, bidders=[("Absent", .05, .02, 0, 0)], award_rule=rule))
            self.assertEqual(result.loss_shares["Absent"], 0)
            self.assertAlmostEqual(sum(result.loss_shares.values()), 1)
        result = simulate(replace(self.base, n_competitors=1, award_rule="second_lowest",
                                  bidders=[("Absent", .05, .02, 0, 0)]))
        self.assertEqual(result.loss_shares["No award (only our bid)"], 1)

    def test_history(self):
        rows = history_rules("tender,region,bidder,bid_eur,winner\nA,R,X,97,yes\nA,R,Y,103,no\n"
                             "B,R,X,194,no\nB,R,Y,206,yes\nC,R,Z,500,yes")
        self.assertEqual(rows[0]["market_gap_pct"], -3)
        self.assertIsNone(rows[0]["bid_probability_pct"])
        self.assertIsNone(rows[2]["market_gap_pct"])
        self.assertIn("1 confirmed wins", rows[0]["evidence"])
