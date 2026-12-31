"""Reconstruct masked positions and check predicted replies using the referee.

Only the verifier is allowed to step complete sampled armies. It enumerates
legal replies AND recaptures with the game engine, not a second route filter.
"""

import argparse
from collections import Counter
from pathlib import Path
from random import Random

from junqi.envs.game import rotate
from junqi.search.counterplay import Capture, compare
from junqi.search.evidence import ORIGINS, Evidence
from junqi.search.sampling import Sampler, opening, supported
from junqi.search.tree import Simulation
from junqi.training.branches import decision
from junqi.training.storage import records
from scripts.after_rows import grouped
from scripts.recall_trial import verify


def simulate(v, board, attack, rank):
    state = Simulation(board, v.history)
    if state.decision() != v or state.game.get_global_state()[0][attack[1]] != -rank:
        raise ValueError("incorrect hypothetical identity or prefix")
    state.move(attack)
    if state.prefix[-1][3] != 2 or state.game.is_terminal():
        return []
    replies = []
    for action in state.decision().actions:
        src, dst = rotate(action, 1)
        if src != attack[1] or v.board[dst] <= 0 or dst == attack[0]:
            continue
        line = Simulation(board, v.history)
        line.move(attack)
        line.move(action)
        if line.prefix[-1][3] != 1:
            continue
        cover = 0
        if not line.game.is_terminal():
            for counter in line.decision().actions:
                if counter[1] != dst:
                    continue
                branch = Simulation(board, v.history)
                branch.move(attack)
                branch.move(action)
                branch.move(counter)
                if branch.prefix[-1][3] == 1:
                    cover = max(cover, v.board[counter[0]])
        replies.append(Capture(rank, dst, cover))
    return replies


def check_all(v, old, alt):
    def policy(u, _):
        return compare(u, old, alt)

    result = policy(v, None)
    verify(v, None, result, policy=policy)
    e = Evidence(v.history, stable_sampling=True)
    j = old[1]
    ranks = supported(e)[j]
    sampler = Sampler(e, [[1.0] * 12 for _ in ORIGINS])
    rng = Random(107)
    expected = [[], []]
    for rank in sorted(ranks):
        board = opening(v)
        for token, r in sampler.draw(rng, fixed={e.at[j]: rank}).items():
            board[token] = -r
        for i, attack in enumerate((old, alt)):
            expected[i].extend(simulate(v, board, attack, rank))
    if tuple(tuple(sorted(x)) for x in expected) != result:
        raise ValueError("possible recaptures disagree with engine")
    return Counter(
        positions=1,
        identities=len(ranks),
        replies=sum(map(len, result)),
        covered=sum(bool(c.cover) for row in result for c in row),
        added=len(result.added()),
    )


def run(sources, results):
    total = Counter()
    for (n, row), rec in zip(grouped(sources), records(results), strict=True):
        if rec["layout"] != n or rec["key"] != row["key"]:
            raise ValueError("wrong layout")
        for z in rec["roots"]:
            first, side, t = z["first"], z["side"], z["t"]
            ref = row["pair"][first]
            old, alt = tuple(z["old"]), tuple(z["proposal"]["move"])
            if ref["events"][t][:3] != [side, *rotate(old, side)]:
                raise ValueError("wrong reference")
            total.update(check_all(decision(ref, t), old, alt))
        total["layouts"] += 1
    if not total["positions"]:
        raise ValueError("no test positions")
    print(dict(total))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("results", type=Path)
    p.add_argument("sources", type=Path, nargs="+")
    run(**vars(p.parse_args()))
