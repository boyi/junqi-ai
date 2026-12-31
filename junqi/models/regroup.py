"""125. Reconsider moving a bomb again after seeing the opponent's reply."""

from math import log

import torch

from junqi._engine import moves
from junqi.envs.game import CAMPS
from junqi.models.assault import distance
from junqi.models.informed import exchange
from junqi.models.tempo import rail
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard, entrances
from junqi.search.paired_reply import check
from junqi.search.safety import choices

OPENING = 48


def repeat(v, action):
    i, j = action
    h = v.history
    return (
        2 <= len(h) < OPENING
        and v.board[i] == 10
        and not v.board[j]
        and h[-2][0] == 0
        and h[-2][2] == i
        and h[-2][3] == 0
        and h[-1][0] == 1
    )


def offer(v, old, prior):
    """Find the strongest permitted move by a different, non-bomb piece."""
    check(v)
    if len(prior) != len(v.actions):
        raise ValueError("bad prior")
    if not repeat(v, old):
        return None
    return other(v, prior)


def other(v, prior):
    """Highest-prior allowed non-bomb move at either decision."""
    check(v)
    if len(prior) != len(v.actions):
        raise ValueError("bad prior")
    guard = Guard(v, Evidence(v.history))
    if guard.forced or guard.danger or guard.probes:
        return None
    allowed = choices(v, guard=guard)
    for k in sorted(range(len(prior)), key=lambda a: -prior[a]):
        if prior[k] <= 0:
            break
        i, j = v.actions[k]
        if v.board[i] == 10 or (i, j) not in allowed:
            continue
        if j < 10 and v.board[j] == -13 and not v.moved[j] and 2 <= v.board[i] <= 9:
            continue
        return k, guard
    return None


def features(v, prior, old, alt, guard, *, bomb_event=-2):
    """Every row describes a move under the same pre-decision evidence."""
    check(v)
    b = v.board
    start, bomb = v.history[bomb_event][1:3]
    u, w, out = v.history[-1][1:4]
    home = b.index(12)
    targets = [z for z in (1, 3) if 12 in guard.known.get(z, ())]
    gates = set().union(*(entrances(z) for z in targets))
    current = moves(guard.possible, 1)
    pressure = {i for i, j in current if j == bomb}
    allies = [a for a, d in v.actions if d == w]
    common = [
        len(v.history) / OPENING,
        v.quiet / 70,
        b.count(10) / 2,
        sum(7 <= r <= 9 for r in b) / 4,
        sum(r < 0 for r in b[30:]) / 8,
        sum(r > 0 for r in b[:30]) / 8,
        u // 5 / 11,
        w // 5 / 11,
        w in CAMPS,
        out == 1,
        out == 3,
        min(distance(u, bomb), 10) / 10,
        min(distance(w, bomb), 10) / 10,
        distance(start, bomb) / 14,
        bomb in CAMPS,
        rail(bomb),
        bomb // 5 / 11,
        min(len(pressure), 4) / 4,
        w in pressure,
        bomb in allies,
        w == start,
        any(x == bomb and b[y] < 0 for x, y in v.actions),
        any(x == bomb and b[y] < 0 and not v.moved[y] for x, y in v.actions),
        -12 in b,
        any(h[5] >= 0 for h in v.history),
    ]

    def row(k):
        i, j = v.actions[k]
        r = b[i]
        q = prior[k]
        post = guard.possible.copy()
        post[i], post[j] = 0, r
        # Geometry conditional on surviving. Reachability uses the most
        # mobile possible rank, never a rank supplied by the referee.
        own = moves(post, 0)
        counter = moves(post, 1)
        onward = [y for a, y in own if a == j]
        risk = {a for a, y in counter if y == j}
        remove, live = exchange(r, tuple(guard.known[j])) if b[j] < 0 else (0.0, 1.0)
        return common + [
            r / 10,
            r == 10,
            r == 1,
            7 <= r <= 9,
            i // 5 / 11,
            j // 5 / 11,
            j % 5 in (0, 4),
            i in CAMPS,
            j in CAMPS,
            rail(j),
            (i // 5 - j // 5) / 11,
            distance(i, j) / 14,
            j == start,
            j == u,
            j == w,
            b[j] < 0,
            v.moved[j],
            remove,
            live,
            j in gates,
            distance(j, home) / 14,
            min((distance(j, f) for f in targets), default=14) / 14,
            min(4, len(risk)) / 4,
            w in risk,
            any(y == home for _, y in counter),
            min(len(onward), 16) / 16,
            min(sum(b[z] < 0 for z in onward), 5) / 5,
            any(y in targets for y in onward),
            any(y in gates for y in onward),
            min(len(own), 60) / 60,
            min(len(counter), 60) / 60,
            q,
            max(-16, log(max(q, 1e-10))) / 16,
        ]

    return [row(v.actions.index(old)), row(alt)]


WIDTH = 58


class Comparison(torch.nn.Module):
    """A shared scorer. Reversing the candidate order negates the estimated gain."""

    def __init__(self):
        super().__init__()
        self.value = torch.nn.Sequential(
            torch.nn.Linear(WIDTH, 24),
            torch.nn.SiLU(),
            torch.nn.Linear(24, 12),
            torch.nn.SiLU(),
            torch.nn.Linear(12, 1, bias=False),
        )

    def forward(self, x):
        a, b = self.value(x).squeeze(-1).unbind(-1)
        return (b - a).tanh()

    @torch.no_grad()
    def prefer(self, rows):
        return self(torch.tensor(rows, dtype=torch.float32)).item() > 0.0


def restore(state):
    with torch.random.fork_rng(devices=[]):
        net = Comparison()
        net.load_state_dict({k: torch.tensor(v) for k, v in state.items()})
        if not all(p.isfinite().all() for p in net.parameters()):
            raise ValueError("nonfinite weights")
        return net.eval()


def switch(mode, net, x, staged):
    """The first eligible repeat consumes the offer, including a rejection."""
    if mode == "always":
        return True
    if mode == "staged":
        return staged
    if mode == "learned":
        return net.prefer(x)
    if mode == "combined":
        return staged or net.prefer(x)
    raise ValueError("unknown regroup policy")
