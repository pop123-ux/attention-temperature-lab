import math
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

from attention import LOGITS, TEMPERATURES, entropy, softmax_attention
from plots import entropy_svg, weights_svg

ROOT = Path(__file__).resolve().parent.parent


class Trends(unittest.TestCase):
    def test_weights_sum_to_one(self):
        for t in TEMPERATURES:
            self.assertAlmostEqual(sum(softmax_attention(LOGITS, t)), 1.0)

    def test_entropy_rises_with_temperature(self):
        low, mid, high = (entropy(softmax_attention(LOGITS, t)) for t in TEMPERATURES)
        self.assertLess(low, mid)
        self.assertLess(mid, high)
        self.assertLess(high, math.log(len(LOGITS)))

    def test_top_weight_falls_with_temperature(self):
        low, mid, high = (softmax_attention(LOGITS, t)[0] for t in TEMPERATURES)
        self.assertGreater(low, mid)
        self.assertGreater(mid, high)

    def test_order_of_weights_is_unchanged(self):
        for t in TEMPERATURES:
            weights = softmax_attention(LOGITS, t)
            self.assertEqual(weights, sorted(weights, reverse=True))

    def test_ratio_of_top_two_is_exp_of_gap_over_t(self):
        for t in TEMPERATURES:
            w = softmax_attention(LOGITS, t)
            self.assertAlmostEqual(w[0] / w[1], math.exp((LOGITS[0] - LOGITS[1]) / t))


class EdgeCases(unittest.TestCase):
    def test_equal_logits_ignore_temperature(self):
        for t in TEMPERATURES:
            self.assertAlmostEqual(entropy(softmax_attention([3.0] * 4, t)), math.log(4))

    def test_large_logits_do_not_overflow(self):
        self.assertEqual(softmax_attention([10000.0, 0.0], 0.5), [1.0, 0.0])
        self.assertEqual(entropy([1.0, 0.0]), 0.0)

    def test_bad_input_is_rejected(self):
        for logits, t in (([], 1), ([1.0], 0), ([1.0], -1), ([1.0], math.inf), ([1.0], math.nan)):
            with self.assertRaises(ValueError):
                softmax_attention(logits, t)


class Regressions(unittest.TestCase):
    def test_tiny_temperature_does_not_give_nan(self):
        self.assertEqual(softmax_attention([1, 2], 1e-320), [0.0, 1.0])
        self.assertEqual(softmax_attention([2, 2], 1e-320), [0.5, 0.5])

    def test_non_finite_logits_are_rejected(self):
        for bad in (math.inf, -math.inf, math.nan):
            for logits in ([bad, 1.0], [1.0, bad], [bad]):
                with self.assertRaises(ValueError):
                    softmax_attention(logits, 1.0)

    def test_huge_gap_with_huge_temperature(self):
        # max - min overflows here, although the scaled gap is only 2
        low, high = softmax_attention([-1e308, 1e308], 1e308)
        self.assertAlmostEqual(high / low, math.exp(2))


class Plots(unittest.TestCase):
    def test_committed_svgs_match_the_code(self):
        for name, draw in (("weights.svg", weights_svg), ("entropy.svg", entropy_svg)):
            text = (ROOT / "plots" / name).read_text(encoding="utf-8")
            ET.fromstring(text)
            self.assertEqual(text, draw(LOGITS, TEMPERATURES))


if __name__ == "__main__":
    unittest.main()
