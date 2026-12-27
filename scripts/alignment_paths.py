"""Detect reference positions with the same outcome in every optimal alignment."""
from collections import Counter
from math import isqrt


# One bit per possible classification of a reference character.
CORRECT, DELETED, SUBSTITUTED = 1, 2, 4


def _advance(plus, minus, matches, mask):
    """One row of Myers' bit-vector recurrence for unit-cost edit distance.

    Bit j of plus/minus encodes the horizontal change from column j to
    j+1. The carry in the addition propagates through runs of +1. On a
    diagonal, distance either stays equal or increases by one. On a
    vertical, it can also decrease. Retain the edges that attain the
    minimum, including ties, for the later reverse traversal.
    """
    equal = (((matches & plus) + plus) ^ plus) | matches | minus
    # Move to destination column indices. Column zero is always a deletion.
    delete = (((minus | ~(equal | plus)) << 1) | 1) & mask
    decrease = (plus & equal) << 1
    next_plus = (decrease | ~(equal | delete)) & mask
    next_minus = delete & equal
    substitute = (~equal << 1) & mask
    return next_plus, next_minus, delete, substitute


def _through_insertions(reachable, insert):
    """Follow all optimal horizontal edges back within this row."""
    distance = 1
    while insert:
        expanded = reachable | ((reachable & insert) >> distance)
        if expanded == reachable:
            break
        reachable = expanded
        # Double the length of a continuous run, including long hallucinations.
        insert &= insert << distance
        distance *= 2
    return reachable


def reference_states(reference: str, text: str) -> bytearray:
    """Possible outcomes at each reference position, over all shortest paths.

    Save one checkpoint per square-root-sized block. Recompute each block
    once on the way back, so a full lecture needs no dense edit matrix.
    """
    n, m = len(reference), len(text)
    if not reference or not text or reference == text:
        return bytearray([CORRECT if text else DELETED]) * n
    matches = {}
    for j, char in enumerate(text):
        matches[char] = matches.get(char, 0) | (1 << j)
    stride = max(1, isqrt(n))
    mask = (1 << (m + 1)) - 1
    checkpoints = []
    plus, minus = mask, 0
    for i, char in enumerate(reference):
        if i % stride == 0:
            checkpoints.append((plus, minus))
        plus, minus, _, _ = _advance(plus, minus, matches.get(char, 0), mask)

    # Start at the lower right. Every set bit is a column that can reach
    # the end of the matrix on a minimum-cost path.
    states = bytearray(n)
    reachable = 1 << m
    while checkpoints:
        plus, minus = checkpoints.pop()
        start = stride * len(checkpoints)
        rows = []
        for char in reference[start:start + stride]:
            hit = matches.get(char, 0)
            plus, minus, delete, sub = _advance(plus, minus, hit, mask)
            rows.append((plus << 1, delete, sub, hit << 1))
        while rows:
            insert, delete, sub, hit = rows.pop()
            reachable = _through_insertions(reachable, insert)
            correct, missing, wrong = reachable & hit, reachable & delete, reachable & sub
            states[start + len(rows)] = (
                (CORRECT if correct else 0)
                | (DELETED if missing else 0)
                | (SUBSTITUTED if wrong else 0)
            )
            reachable = missing | ((correct | wrong) >> 1)
    return states


def invariant_changes(reference: str, before: str, after: str) -> dict[str, int]:
    """Count only transitions forced at the same position on both sides."""
    old = reference_states(reference, before)
    new = reference_states(reference, after)
    return count_changes(old, new)


def count_changes(old: bytearray, new: bytearray) -> dict[str, int]:
    """Count transitions on a shared range of two whole-reference alignments."""
    pairs = Counter(zip(old, new, strict=True))
    unique = (CORRECT, DELETED, SUBSTITUTED)
    return {
        "recovered": pairs[DELETED, CORRECT],
        "lost_correct": pairs[CORRECT, DELETED],
        "fixed_substitution": pairs[SUBSTITUTED, CORRECT],
        "new_substitution": pairs[CORRECT, SUBSTITUTED],
        "ambiguous_before": sum(state not in unique for state in old),
        "ambiguous_after": sum(state not in unique for state in new),
    }
