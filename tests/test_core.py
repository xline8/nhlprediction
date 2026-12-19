"""Unit tests for the pure pricing core. No NHL data needed."""

import math
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "models"))

from core import (  # noqa: E402
    apply_temperature,
    blend_p,
    logit_of,
    markets,
    platt_apply,
    recommend,
    sog_adjust,
)


class TestMarkets(unittest.TestCase):
    def test_probabilities_sum_to_one(self):
        mk = markets(3.1, 2.7, rho=-0.15)
        self.assertAlmostEqual(mk["p_reg_h"] + mk["p_draw"] + mk["p_reg_a"], 1.0, places=9)

    def test_symmetric_lambdas(self):
        mk = markets(3.0, 3.0)
        self.assertAlmostEqual(mk["p_reg_h"], mk["p_reg_a"], places=9)
        self.assertAlmostEqual(mk["tt_h_o25"], mk["tt_a_o25"], places=9)

    def test_higher_lambda_more_goals(self):
        low = markets(2.0, 2.0)
        high = markets(3.5, 3.5)
        self.assertGreater(high["o55"], low["o55"])
        self.assertGreater(high["btts"], low["btts"])

    def test_sog_ladder_complements(self):
        mk = markets(3.0, 3.0, sog_exp=58.0)
        for row in mk["sog_ladder"].values():
            self.assertAlmostEqual(row["over"] + row["under"], 1.0, places=9)


class TestLayers(unittest.TestCase):
    def test_blend_endpoints(self):
        self.assertAlmostEqual(blend_p(0.7, 0.4, 1.0), 0.7, places=9)
        self.assertAlmostEqual(blend_p(0.7, 0.4, 0.0), 0.4, places=9)

    def test_temperature_identity(self):
        self.assertAlmostEqual(apply_temperature(0.63, 1.0), 0.63, places=9)

    def test_temperature_shrinks(self):
        self.assertLess(apply_temperature(0.9, 2.0), 0.9)
        self.assertGreater(apply_temperature(0.9, 2.0), 0.5)

    def test_logit_roundtrip(self):
        p = 0.73
        self.assertAlmostEqual(1 / (1 + math.exp(-logit_of(p))), p, places=9)

    def test_sog_adjust_direction(self):
        beta = [0.0, 1.0, 0.02, -0.05]
        base = sog_adjust(beta, 0.5, 0.0, 0.0)
        self.assertGreater(sog_adjust(beta, 0.5, 5.0, 0.0), base)
        self.assertLess(sog_adjust(beta, 0.5, 0.0, 5.0), base)
        self.assertAlmostEqual(sog_adjust(beta, 0.5, None, None), base, places=12)

    def test_platt_identity(self):
        triple = (0.5, 0.25, 0.25)
        out = platt_apply(triple, [1.0, 1.0, 1.0], [0.0, 0.0, 0.0])
        # One-vs-rest identity then renormalise: not exactly the input,
        # but order and sum must hold.
        self.assertAlmostEqual(sum(out), 1.0, places=9)
        self.assertGreater(out[0], out[1])

    def test_recommend_cap(self):
        mk = markets(4.5, 1.5)
        main, _alt = recommend(mk, 0.95, "AAA", "BBB")
        self.assertLessEqual(main["p"], 0.78)
        self.assertAlmostEqual(main["fair"], 1.0 / main["p"], places=9)


if __name__ == "__main__":
    unittest.main()
