"""Describe immediate combat risk from public prefixes, independent of the rollout."""

import json
from collections import Counter

from junqi.search.census206 import Census
from junqi.search.evidence import combat
from scripts.worlds208 import CASES, example


def counts(v, m):
    i, j = m
    if m not in v.actions or v.board[j] != -13:
        raise ValueError("expected a legal attack on an unknown piece")
    census = Census(v, [j])
    outcomes = Counter()
    for (rank,), n in census.counts.items():
        outcomes[combat(v.board[i], rank)] += n
    return tuple(outcomes[k] for k in (1, 3, 2))


if __name__ == "__main__":
    for r in json.loads(CASES.read_text()):
        v, _, _, h = example(r)
        m = tuple(r["safe"][0])
        print(len(h) + 1, m, counts(v, m), flush=True)
