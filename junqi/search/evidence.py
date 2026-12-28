"""Constraints over the 25 original enemy identities, including captured pieces."""

from functools import lru_cache

from junqi._engine import moves
from junqi.envs.game import CAMPS
from junqi.models.belief import INITIAL
from junqi.models.informed import COUNTS

ORIGINS = tuple(INITIAL)
RANKS = tuple(range(1, 13))


def combat(attacker, defender):
    if defender == 12:
        return 4
    if 10 in (attacker, defender) or attacker == defender:
        return 3
    if attacker == 1 and defender == 11:
        return 1
    return 1 if attacker > defender else 2


@lru_cache(None)
def compatible(away, own, outcome, revealed):
    dead = outcome in ((2, 3) if away else (1, 3))
    return frozenset(
        r
        for r in RANKS
        if (combat(r, own) if away else combat(own, r)) == outcome
        and ((dead and r == 9) == revealed)
    )


@lru_cache(None)
def regular_moves(i):
    empty = [0] * 60
    empty[i] = 2
    return frozenset(j for _, j in moves(empty, 0))


def turns(i, j, occupied):
    """Only engineers can take a railway detour, even between nearby stations."""
    if j not in regular_moves(i):
        return True
    if i % 5 != j % 5 and i // 5 != j // 5:
        return False  # A single diagonal road to or from a camp.
    stride = 5 if i % 5 == j % 5 else 1
    return any(k in occupied for k in range(min(i, j) + stride, max(i, j), stride))


class Evidence:
    """Only consumes the moving player's canonical View.history."""

    def __init__(self, history, *, stable_sampling=False):
        self.stable_sampling = stable_sampling
        self.options = dict(INITIAL)
        self.at = {i: i for i in ORIGINS}
        self.steps = dict.fromkeys(ORIGINS, 0)
        self.kills = dict.fromkeys(ORIGINS, 0)
        occupied = set(range(60)) - CAMPS
        for away, i, j, outcome, own, _, flag in history:
            if away:
                token = self.at.pop(i)
                self.steps[token] += 1
                self.options[token] = self.options[token] - {11, 12}
                if turns(i, j, occupied):
                    self.options[token] &= {1}
                if outcome in (0, 1, 4):
                    self.at[j] = token
            elif outcome:
                token = self.at[j]
                if outcome != 2:
                    del self.at[j]
            if outcome:
                self.options[token] &= compatible(away, own, outcome, flag >= 0)
                if outcome == (1 if away else 2):
                    self.kills[token] += 1
            if flag >= 0:
                self.options[flag] &= {12}
            occupied.discard(i)
            if outcome == 3:
                occupied.discard(j)
            else:
                occupied.add(j)
        self.location = {token: cell for cell, token in self.at.items()}
        # Dead identities consume the same finite stock as live identities.
        available = list(COUNTS)
        fixed = set()
        while True:
            singles = [t for t in ORIGINS if t not in fixed and len(self.options[t]) == 1]
            if not singles:
                break
            for t in singles:
                fixed.add(t)
                r = next(iter(self.options[t]))
                available[r] -= 1
                if available[r] < 0:
                    raise ValueError("inconsistent rank count")
            exhausted = {r for r in RANKS if not available[r]}
            for t in self.options.keys() - fixed:
                self.options[t] = self.options[t] - exhausted
        if not all(self.options.values()):
            raise ValueError("inconsistent public evidence")

    def features(self):
        return [
            [i, self.location.get(i, 60), min(self.steps[i], 5), min(self.kills[i], 4)]
            + [int(rank in self.options[i]) for rank in RANKS]
            for i in ORIGINS
        ]
