"""Check the compact alignment against a separate, dense edit matrix."""
import sys
import unittest
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from alignment_paths import CORRECT, DELETED, SUBSTITUTED, invariant_changes, reference_states


def _distances(reference, text):
    rows = [list(range(len(text) + 1))]
    for i, x in enumerate(reference, 1):
        previous = rows[-1]
        row = [i]
        for j, y in enumerate(text, 1):
            row.append(min(row[-1] + 1, previous[j] + 1, previous[j - 1] + (x != y)))
        rows.append(row)
    return rows


def _possible(reference, text):
    # A step belongs to a shortest path exactly when the cheapest prefix,
    # step and cheapest suffix together achieve the global optimum.
    n, m = len(reference), len(text)
    prefix = _distances(reference, text)
    suffix = _distances(reference[::-1], text[::-1])
    best = prefix[n][m]
    result = bytearray(n)
    for i, char in enumerate(reference):
        for j in range(m + 1):
            if prefix[i][j] + 1 + suffix[n - i - 1][m - j] == best:
                result[i] |= DELETED
            if j < m:
                error = char != text[j]
                if prefix[i][j] + error + suffix[n - i - 1][m - j - 1] == best:
                    result[i] |= SUBSTITUTED if error else CORRECT
    return result


class AllPathsTests(unittest.TestCase):
    def test_all_short_pairs_including_empty_runs_repeats_and_ties(self):
        words = ["".join(v) for k in range(5) for v in product("甲乙", repeat=k)]
        for a, b in product(words, repeat=2):
            self.assertEqual(reference_states(a, b), _possible(a, b), (a, b))

    def test_insertions_across_blocks_and_machine_word_boundaries(self):
        x = "请仔细看图A好好想一想" * 9
        for y in ("数字" * 130 + x, x[:4] + "a" * 499 + x[5:], "听完" * 52, x[-70:] + x[:19]):
            self.assertEqual(reference_states(x, y), _possible(x, y))

    def test_two_canonical_paths_can_miss_a_third_valid_position(self):
        # Both leftmost and rightmost placements delete the middle 哈.
        # The third valid path keeps just the middle copy.
        self.assertEqual(reference_states("哈哈哈", "哈"), bytearray([CORRECT | DELETED]) * 3)
        result = invariant_changes("哈哈哈", "哈", "哈哈哈")
        self.assertEqual(result["recovered"], 0)
        self.assertEqual(result["ambiguous_before"], 3)

    def test_fixed_and_introduced_substitutions_are_separate_from_deletions(self):
        self.assertEqual(invariant_changes("甲乙丙", "丁乙丙", "甲乙戊"), {
            "recovered": 0, "lost_correct": 0, "fixed_substitution": 1, "new_substitution": 1,
            "ambiguous_before": 0, "ambiguous_after": 0,
        })


if __name__ == "__main__":
    unittest.main()
