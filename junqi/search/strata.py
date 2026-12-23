"""Estimate short raid risk across intruder ranks and possible enemy flags."""

from random import Random
from zlib import crc32

from junqi._engine import raids
from junqi.envs.game import BASES


def intruder(v, known):
    """Break ties toward the file of our flag, then by canonical square."""
    flag = v.board.index(12)
    return min(
        (x for x in known if x >= 40 and x not in BASES),
        key=lambda x: (abs(x % 5 - flag % 5) + flag // 5 - x // 5, abs(x % 5 - flag % 5), x),
        default=None,
    )


def strata(v, evidence, known, cells, sampler):
    """Draw whole armies, conditioning jointly on both sources of uncertainty.

    Marginal scores are model estimates, not a joint posterior. Weight their
    product on feasible pairs only. Leave a small uniform component in each
    marginal so even a highly unlikely counterexample is checked.
    """
    x = intruder(v, known)
    if x is None:
        return []
    flags = [f for f in (1, 3) if 12 in known.get(f, ())]
    ranks = sorted(known[x])
    if len(flags) * len(ranks) < 2:
        return []

    def weights(p):
        total = sum(p)
        return [0.8 * z / total + 0.2 / len(p) if total else 1 / len(p) for z in p]

    pr = weights([cells[x][r - 1] for r in ranks])
    pf = weights([cells[f][11] for f in flags])
    rng = Random(crc32(str((v.board, v.history, "raid")).encode()))
    draws = []
    for r, p in zip(ranks, pr, strict=True):
        for f, q in zip(flags, pf, strict=True):
            try:
                guess = sampler.draw(rng, fixed={evidence.at[x]: r, evidence.at[f]: 12})
            except ValueError:
                # Individually supported identities can be mutually exclusive.
                continue
            draws.append((guess, p * q))
    total = sum(weight for _, weight in draws)
    if not total:
        raise ValueError("no jointly feasible intruder and flag")
    return [(guess, weight / total) for guess, weight in draws]


def risk(v, evidence, draws, actions):
    """Use one common set of hypotheses for all root actions."""
    estimates = dict.fromkeys(actions, 0.0)
    for guess, weight in draws:
        board = list(v.board)
        for cell, token in evidence.at.items():
            board[cell] = -guess[token]
        for move, danger in zip(actions, raids(board, v.quiet, actions), strict=True):
            if danger:
                estimates[move] += weight
    return estimates
