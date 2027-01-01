"""Estimate the value of keeping a quiet plan versus rescuing an officer."""

from math import log

import torch
from torch import nn

from junqi._engine import moves
from junqi.agents.inference import neural_prior
from junqi.envs.game import CAMPS
from junqi.search import rival_save as guard
from junqi.search.evidence import Evidence, combat
from junqi.search.guard import after, entrances
from junqi.search.sampling import supported

MODES = ("direct", "cover", "conditional")
EVENTS = ("other", "exchange", "open", "covered")
MARGIN = 0.03


def counters(board, src, dst, known):
    """Condition on a surviving officer capturing the senior at dst.

    The move removes the blocker at src. The remaining defenders must
    account for every compatible winning rank with a single answer.
    """
    ranks = [r for r in known[src] if board[dst] < r < 10]
    if not ranks or (src, dst) not in guard.exposed(board):
        return None
    b = after(board, src, dst)
    options = {a for a, t in moves(b, 0) if t == dst and b[a] >= max(ranks)}
    return options


def event(book, target, reply):
    if reply is None or reply[2] != target or reply[3] not in (1, 3):
        return 0
    if reply[3] == 3:
        return 1
    return 3 if book[reply[1]] else 2


def profile(m, b, actions, p, prior):
    i, j = m
    legal = moves(b, 0)
    near = entrances(b.index(12))
    attacks = [(a, z) for a, z in legal if b[z] < 0]
    relay = [a for a, z in attacks if z in (1, 3)]
    danger = contact = advance = bombs = seniors = 0.0
    for (_, z), weights in zip(actions, p, strict=True):
        if z in near:
            advance += sum(weights)
        if b[z] <= 0:
            continue
        contact += sum(weights)
        if b[z] == 10:
            bombs += sum(weights)
        for r, w in enumerate(weights, 1):
            if combat(r, b[z]) in (1, 3):
                danger += w
                if 7 <= b[z] <= 9 and r > b[z]:
                    seniors += w
    rank = b[j]
    return [
        rank / 10,
        rank == 1,
        rank == 10,
        rank >= 7,
        i // 5 / 11,
        j // 5 / 11,
        abs(j % 5 - 2) / 2,
        j in CAMPS,
        j in near,
        i in CAMPS,
        len(legal) / 60,
        len(attacks) / 20,
        sum(a == j for a, _ in attacks) / 4,
        len(relay) / 4,
        sum(a == j for a in relay) / 2,
        prior,
        log(max(1e-8, prior)) / 10,
        danger,
        contact,
        advance,
        bombs,
        seniors,
        max(map(sum, p), default=0.0),
    ]


@torch.no_grad()
def encode(actor, rival, v, old, q):
    guard.play.p.check(v)
    target = q.target
    prior = dict(zip(v.actions, neural_prior(actor, v), strict=True))
    b, a, joint = guard.distribution(actor, rival, v, old)
    if not 7 <= b[target] <= 9 or q.move[0] != (old[0] if target == old[1] else target):
        raise ValueError("wrong rescue target")
    p = joint.tolist()
    c, other, new = guard.distribution(actor, rival, v, q.move)
    raw = [
        min(len(v.history) / 120, 1.0),
        v.quiet / 69,
        sum(r > 0 for r in b) / 25,
        sum(r < 0 for r in b) / 25,
        -12 in b,
        b[target] / 10,
        b[target] == 9,
        b[target] == 8,
        target // 5 / 11,
        abs(target % 5 - 2) / 2,
        target == old[1],
        target in entrances(b.index(12)),
        q.before,
        q.residual,
        *profile(old, b, a, p, prior[old]),
        *profile(q.move, c, other, new.tolist(), prior[q.move]),
    ]
    known = supported(Evidence(v.history))
    book = {}
    mass = [0.0] * 4
    bomb = original = promote = 0.0
    for (i, j), weights in zip(a, p, strict=True):
        if j != target:
            mass[0] += sum(weights)
            continue
        options = counters(b, i, j, known)
        if options is not None:
            book[i] = bool(options)
        for r, w in enumerate(weights, 1):
            if not w:
                continue
            result = combat(r, b[j])
            z = event(book, target, (1, i, j, result))
            mass[z] += w
            if z == 3:
                bomb += w * any(b[k] == 10 for k in options)
                original += w * (old[1] in options)
                promote += w * (r == 9)
    if abs(sum(mass) - 1.0) > 1e-5:
        raise ValueError("missing response probability")
    extra = [
        bomb,
        original,
        promote,
        len(book) / 5,
        sum(book.values()) / 5,
        float(bool(book) and all(book.values())),
        *mass,
    ]
    x = [float(z) for z in raw + extra]
    if len(x) != WIDTH:
        raise ValueError("wrong feature count")
    return x, book


WIDTH = 70
BASIC = 60


class Returns(nn.Module):
    """The conditional heads predict both game scores under the same old-line event."""

    def __init__(self, mode):
        super().__init__()
        if mode not in MODES:
            raise ValueError("unknown model")
        self.mode = mode
        self.size = BASIC if mode == "direct" else WIDTH
        self.trunk = nn.Sequential(
            nn.Linear(self.size, 32), nn.SiLU(), nn.Linear(32, 16), nn.SiLU()
        )
        self.values = nn.Linear(16, 8 if mode == "conditional" else 2)
        if mode == "conditional":
            self.events = nn.Linear(16, 4)

    def forward(self, x):
        h = self.trunk(x[:, : self.size])
        values = self.values(h).sigmoid().reshape(len(x), -1, 2)
        if self.mode != "conditional":
            return values[:, 0], values, None
        logp = x[:, -4:].log() + self.events(h)
        return (logp.softmax(1)[:, :, None] * values).sum(1), values, logp

    @torch.no_grad()
    def margin(self, x):
        a, b = self(torch.tensor([x], dtype=torch.float32))[0][0].tolist()
        return b - a

    def accept(self, actor, rival, v, old, q):
        return self.margin(encode(actor, rival, v, old, q)[0]) > MARGIN


def load(folder, mode):
    model = Returns(mode)
    model.load_state_dict(
        torch.load(folder / f"relief-{mode}.pt", weights_only=True, map_location="cpu")
    )
    return model.eval()
