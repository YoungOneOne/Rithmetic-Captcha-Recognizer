import unittest

from captcha_recognizer.data import normalize_label, split_samples, validate_label
from captcha_recognizer.inference import evaluate_expression


class CoreTests(unittest.TestCase):
    def test_expression_evaluation(self):
        self.assertEqual(evaluate_expression("10+7="), 17)
        self.assertEqual(evaluate_expression("9x8="), 72)
        self.assertEqual(evaluate_expression("4-9="), -5)
        self.assertIsNone(evaluate_expression("9/3="))

    def test_label_validation(self):
        self.assertEqual(normalize_label(" 10*7 "), "10x7=")
        validate_label("10x7=")
        with self.assertRaises(ValueError):
            validate_label("invalid=")

    def test_split_is_deterministic_and_disjoint(self):
        samples = list(range(100))
        first = split_samples(samples, seed=42)
        self.assertEqual(first, split_samples(samples, seed=42))
        self.assertEqual(sum(map(len, first)), 100)
        self.assertFalse(set(first[0]) & set(first[1]))
        self.assertFalse(set(first[0]) & set(first[2]))


if __name__ == "__main__":
    unittest.main()
