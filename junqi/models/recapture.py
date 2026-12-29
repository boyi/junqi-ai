"""Model whether the defender answers the last move by attacking its destination."""

from math import log1p

import torch
from torch import nn

from junqi.envs.game import CAMPS
from junqi.models.formation import restore_into
from junqi.models.informed import exchange
from junqi.models.tempo import rail
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard, entrances
from junqi.search.safety import choices

WIDTH = 8 + 2 * 22


def describe(v, guard, allowed, move):
    i, j = move
    rank = v.board[i]
    targets = guard.known.get(j, ())
    remove, survive = exchange(rank, tuple(sorted(targets))) if targets else (0, 1)
    flag = v.board.index(12)
    return [
        rank / 10,
        rank == 1,
        rank == 10,
        rank >= 7,
        bool(targets),
        min(targets, default=0) / 12,
        max(targets, default=0) / 12,
        len(targets) == 1,
        remove,
        survive,
        remove == 1,
        survive == 1,
        i in entrances(flag),
        j in entrances(flag),
        j in CAMPS,
        rail(j),
        abs(j // 5 - i // 5) / 11,
        abs(j % 5 - i % 5) / 4,
        move in allowed,
        move in guard.hangs,
        move in guard.waste,
        move in guard.saves,
    ]


def groups(v):
    """Only the moving side's view identifies the piece that can be attacked."""
    if not v.history or v.history[-1][0] != 1:
        raise ValueError("expected a preceding opponent move")
    dst = v.history[-1][2]
    other, take = [], []
    for k, (_, j) in enumerate(v.actions):
        (take if j == dst and v.board[j] < 0 else other).append(k)
    return other, take


def options(v, scores):
    """Choose one representative per nonempty group. Keep forced moves exact."""
    other, take = groups(v)
    values = scores[: len(v.actions)]
    idx = values.argmax().item()
    if not other or not take:
        return [idx], None, False
    a = other[values[other].argmax().item()]
    b = take[values[take].argmax().item()]
    guard = Guard(v, Evidence(v.history))
    allowed = choices(v, guard=guard)
    mass = values[take].logsumexp(0) - values[other].logsumexp(0)
    summary = [
        mass.item(),
        (values[b] - values[a]).item(),
        log1p(len(take)),
        log1p(len(other)),
        bool(guard.danger),
        bool(guard.forced),
        v.history[-1][3] != 0,
        min(len(v.history) / 200, 1),
    ]
    for k in (a, b):
        summary += describe(v, guard, allowed, v.actions[k])
    i, j = v.actions[b]
    guaranteed = exchange(v.board[i], tuple(sorted(guard.known[j])))[0] == 1
    return [a, b], summary, guaranteed


class Recapture(nn.Module):
    """Calibrate the odds of contact using the competing replies and rank constraints."""

    def __init__(self):
        super().__init__()
        self.adjust = nn.Sequential(nn.Linear(WIDTH, 32), nn.SiLU(), nn.Linear(32, 1))
        nn.init.zeros_(self.adjust[-1].weight)
        nn.init.zeros_(self.adjust[-1].bias)

    def forward(self, x):
        return x[..., 0] + self.adjust(x).squeeze(-1)


def restore(params):
    if not isinstance(params, dict) or "mode" not in params:
        raise ValueError("invalid recapture policy")
    mode = params["mode"] if isinstance(params["mode"], str) else None
    if mode == "prior" and set(params) == {"mode"}:
        return mode, None
    if mode in ("majority", "average", "robust") and set(params) == {"mode", "state"}:
        with torch.random.fork_rng(devices=[]):
            return mode, restore_into(Recapture(), params["state"])
    raise ValueError("invalid recapture configuration")


@torch.no_grad()
def plans(actor, views, net):
    """Find the two replies without inspecting the root player's private army."""
    if not views:
        return {}
    student = actor.search.entry_replies
    unique = list(dict.fromkeys(views))
    if getattr(actor.search, "breadth", None) is not None:
        from junqi.models.breadth import plans as allocate

        return allocate(actor, unique)
    logits = student(*student.features(actor, unique))
    result = {}
    for v, scores in zip(unique, logits, strict=True):
        idx, desc, guaranteed = options(v, scores)
        if desc is None:
            result[v] = ([v.actions[idx[0]]], {})
            continue
        x = torch.tensor(desc, dtype=torch.float32)
        prior = x[0].sigmoid().item()
        rates = {"prior": prior}
        if net is not None:
            p = net(x).sigmoid().item()
            rates.update(
                average=p, majority=float(p > 0.5), challenge=1.0 if guaranteed else p
            )
        result[v] = ([v.actions[k] for k in idx], rates)
    return result


def combine(rows, refs, sources, mode):
    """Marginalize each pair separately, without weighting one army twice."""
    if mode == "robust":
        mode = "average"
    out = []
    for first, second, weights in refs:
        if second is None:
            out.append(rows[first])
        else:
            out.append(torch.lerp(rows[first], rows[second], weights[mode]))
    a, b = torch.stack(out).reshape(len(sources), 2, 7).unbind(1)
    src = a.new_tensor(sources).unsqueeze(-1)
    values = torch.stack([a[:, 4:], b[:, 4:]], -1).flatten(1)
    return torch.cat([a[:, :4], b[:, :4], src, values], 1)


@torch.no_grad()
def simulate(actor, v, moves, tag, *, refine=None):
    """Branch only on the defender's immediate reply. Reuse the frozen continuation."""
    from junqi.models.contrast import event, worlds
    from junqi.models.entry_replies import advance
    from junqi.search.pursuit import continue_games
    from junqi.search.tree import Simulation, estimates

    _, net = actor.search.recapture
    arms = []
    sources = []
    for source, board in worlds(actor.search, v, tag=tag):
        sources.append(1 - source)
        for move in moves:
            sim = Simulation(board, v.history)
            if sim.decision() != v:
                raise ValueError("sample changed the acting player's observation")
            sim.move(move)
            view = None if sim.game.is_terminal() else sim.decision()
            arms.append((board, move, sim, view))
    actions = plans(actor, [obs for *_, obs in arms if obs is not None], net)
    if refine is not None:
        refine(actions)
    sims, refs = [], []
    for board, move, sim, obs in arms:
        i = len(sims)
        sims.append(sim)
        if obs is None:
            refs.append((i, None, {}))
            continue
        replies, weights = actions[obs]
        sim.move(replies[0])
        if len(replies) == 1:
            refs.append((i, None, {}))
            continue
        other = Simulation(board, v.history)
        other.move(move)
        if other.decision() != obs:
            raise ValueError("reply branches disagree on defender view")
        other.move(replies[1])
        refs.append((i, len(sims), weights))
        sims.append(other)

    rows = [[float(j == event(s.prefix)) for j in range(4)] for s in sims]
    for t in range(2, 9):
        if t in (3, 4):
            advance(actor, actor.search.entry_replies, sims)
        elif t > 4:
            continue_games(actor, sims)
        if t in (2, 4, 8):
            for row, value in zip(rows, estimates(actor.search, sims), strict=True):
                row.append(value)
    return torch.tensor(rows, dtype=torch.float32), refs, sources
