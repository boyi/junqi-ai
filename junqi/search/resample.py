"""Repeat close root searches before applying the shared tactical checks."""

from itertools import pairwise
from math import fsum

# The empty suffix belongs to the original 075 draw.
BATCHES = (b"/resample076/1", b"/resample076/2")


def close(scores):
    """Compare adjacent contenders, including runners-up behind a vetoed leader."""
    ranked = sorted((x for x in scores if x >= 0.15), reverse=True)
    return any(4 * b >= 3 * a for a, b in pairwise(ranked))


def combine(initial, search):
    """Pool root policies, including zero probability for a pruned move.

    Each batch has its own tree and does its own candidate screening. Every
    score vector is in the original view's legal-action order. A single action
    is picked downstream, after the usual defensive and terminal checks.
    """
    if not close(initial):
        return initial
    rows = [initial, *(search(tag) for tag in BATCHES)]
    return [fsum(column) / len(rows) for column in zip(*rows, strict=True)]
