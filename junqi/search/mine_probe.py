"""Exploratory two-move probe, kept separate from the frozen 096 policy."""

from random import Random
from typing import NamedTuple

from junqi._engine import moves
from junqi.search.evidence import ORIGINS, Evidence
from junqi.search.flag_window import survives
from junqi.search.guard import after
from junqi.search.paired_reply import check
from junqi.search.rescue import Defence
from junqi.search.sampling import Sampler, opening, supported
from junqi.search.tree import Simulation


class Probe(NamedTuple):
    move: tuple[int, int]
    # Conditional identities in canonical cell order, never observed ranks.
    hypotheses: tuple[tuple[int, int], ...]

    def reply(self, v):
        """Only on our next turn after the engineer successfully cleared the mine."""
        check(v)
        i, j = self.move
        take = (j, j - 5)
        if (
            len(v.history) >= 2
            and v.history[-2][:5] == (0, i, j, 1, 1)
            and v.board[j] == 1
            and take in v.actions
            and 12 in Defence(v).guard.known.get(j - 5, ())
        ):
            return take


def feasible(v, e, fixed):
    # Check that at least one complete hypothetical opening reproduces the
    # public prefix. A failed draw never establishes impossibility.
    sampler = Sampler(e, [[1.0] * 12 for _ in ORIGINS])
    rng = Random(96095)
    for _ in range(8):
        b = opening(v)
        for i, r in sampler.draw(rng, fixed=fixed).items():
            b[i] = -r
        try:
            s = Simulation(b, v.history)
        except ValueError:
            continue
        if not s.game.is_terminal() and s.decision() == v:
            return True
    return False


def attempt(v, old):
    """Find a conditional flag race when every other move has a forced loss.

    The engineer can only survive attacking a mine here. Immobilize any
    possible reply source that could capture it or our flag, then require
    a joint matching, a replayable witness and a defence against every
    public reply under that hypothesis. No frequency estimate is implied.
    """
    check(v)
    if old not in v.actions:
        raise ValueError("illegal original move")
    probes = {
        m
        for m in v.actions
        if v.board[m[0]] == 1 and m[1] in (6, 8) and v.board[m[1]] == -13
    }
    if not probes or len(v.actions) < 2:
        return
    d = Defence(v)
    survivors = set(v.actions) - d.check(v.actions, 2, False)
    if len(survivors) != 1 or old in survivors or not survivors <= probes:
        return
    (m,) = survivors
    i, j = m
    flag = j - 5
    known = d.guard.known
    if 12 not in known.get(flag, ()) or 11 not in known[j]:
        return
    hypothesis = {flag: 12, j: 11}
    b = after(list(v.board), i, j)
    for cell, ranks in known.items():
        if cell != j:
            b[cell] = -min(ranks)
    for cell, target in moves(b, 1):
        if target == j or b[target] == 12:
            if 11 not in known[cell]:
                return
            hypothesis[cell] = 11
    e = Evidence(v.history, stable_sampling=True)
    fixed = {e.at[k]: r for k, r in hypothesis.items()}
    for token, r in fixed.items():
        e.options[token] = frozenset({r})
    try:
        conditioned = supported(e)
    except ValueError:
        return
    del conditioned[j]
    if survives(b, j, conditioned) and feasible(v, e, fixed):
        return Probe(m, tuple(sorted(hypothesis.items())))
