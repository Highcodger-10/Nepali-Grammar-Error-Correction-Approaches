import sys
import unittest
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from split_dataset import split_of


class TestSplitOf(unittest.TestCase):
    def test_same_sentence_always_same_split(self):
        s = "उनी घर गए ।"
        self.assertEqual({split_of(s, 0.05, 0.05, 42) for _ in range(10)}, {split_of(s, 0.05, 0.05, 42)})

    def test_shares_are_roughly_right(self):
        counts = Counter(split_of(f"वाक्य {i}", 0.05, 0.05, 42) for i in range(100_000))
        self.assertAlmostEqual(counts["train"] / 100_000, 0.90, delta=0.01)
        self.assertAlmostEqual(counts["valid"] / 100_000, 0.05, delta=0.01)
        self.assertAlmostEqual(counts["test"] / 100_000, 0.05, delta=0.01)

    def test_seed_changes_assignment(self):
        sentences = [f"वाक्य {i}" for i in range(1000)]
        a = [split_of(s, 0.05, 0.05, 1) for s in sentences]
        b = [split_of(s, 0.05, 0.05, 2) for s in sentences]
        self.assertNotEqual(a, b)


if __name__ == "__main__":
    unittest.main()
