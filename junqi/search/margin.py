"""Compare a quiet move with a possible rescue using only the moving side's view."""

from dataclasses import dataclass
from math import fsum

import torch

from junqi._engine import moves
from junqi.agents.inference import neural_prior
from junqi.envs.game import Action
from junqi.search import pursuit
from junqi.search.evidence import ORIGINS, Evidence, turns
from junqi.search.guard import Guard, after
from junqi.search.paired_reply import check


@dataclass(frozen=True)
class Offer:
    old: Action
    new: Action


def eligible(v, old, *, whole=False):
    check(v)
    if old not in v.actions:
        raise ValueError("illegal reference")
    return (
        len(v.history) >= (1 if whole else 8)
        and not v.board[old[1]]
        and v.quiet < 60
        and (whole or any(v.moved[i] and v.board[i] == -13 for i in range(30, 60)))
        and any(5 <= r <= 8 for r in v.board)
    )


def forecast(actor, v, e, g, *, whole=False):
    probs = actor.search.distribution(e, v.history).tolist()
    rows = {}
    for i, ranks in g.known.items():
        if not whole and (not v.moved[i] or i < 30):
            continue
        row = probs[ORIGINS.index(e.at[i])]
        mass = fsum(row[r - 1] for r in ranks)
        rows[i] = {
            r: 0.8 * row[r - 1] / max(mass, 1e-12) + 0.2 / len(ranks)
            for r in ranks
            if r <= 9
        }
    return rows


def exposed(g, rows, m, *, only=None):
    """For each officer, the worst chance of a clean capture by one intruder.

    Check recaptures on the board *after* both moves. Only count attackers
    that survive outright and cannot even be traded away immediately.
    """
    b = after(g.possible, *m)
    occupied = {i for i, r in enumerate(b) if r}
    losses = {}
    for x, y in moves(b, 1):
        if only is not None and y != only:
            continue
        if x not in rows or not 5 <= b[y] <= 8 or turns(x, y, occupied):
            continue
        if not any(r > b[y] for r in rows[x]):
            continue
        reply = after(b, x, y)
        strongest = max((b[a] for a, z in moves(reply, 0) if z == y), default=0)
        mass = fsum(w for r, w in rows[x].items() if r > max(b[y], strongest))
        if mass:
            losses[y] = max(losses.get(y, 0), mass * b[y])
    return fsum(losses.values())


def certain(v, m):
    """The weakest compatible identity wins and survives even our best recapture."""
    g = Guard(v, Evidence(v.history))
    weakest = {
        k: {min(rs): 1}
        for k, rs in g.known.items()
        if k >= 30 and v.moved[k] and max(rs) <= 9
    }
    return exposed(g, weakest, m) > 0


@torch.no_grad()
def propose(actor, v, old, *, whole=False):
    if not eligible(v, old, whole=whole):
        return
    e = Evidence(v.history)
    g = Guard(v, e)
    if g.forced or g.danger or g.probes:
        return
    rows = forecast(actor, v, e, g, whole=whole)
    before = exposed(g, rows, old)
    if before < 1:
        return
    options = [
        m
        for m in v.actions
        if m != old
        and not v.board[m[1]]
        and m in g.allowed
        and exposed(g, rows, m) <= 0.5 * before
    ]
    if not options:
        return
    safe = pursuit.screen(v, old, options)
    if safe:
        prior = neural_prior(actor, v)
        return Offer(
            old,
            max(
                (m for m in options if m in safe),
                key=lambda m: prior[v.actions.index(m)],
            ),
        )


DRAWS = 12
INPUT_SEED = 15901
LABEL_SEED = 15902


@torch.no_grad()
def sample(base, v, q, seed):
    from junqi.search import matched, paired_reserve

    check(v)
    worlds = paired_reserve.sample(
        base.actor, base.base.nets, v, count=DRAWS, seed=seed
    )
    if len(worlds) != DRAWS:
        raise ValueError("incomplete arms")
    sims = list(matched.starts(v, q.old, q.new, worlds))
    scores = matched.finish(base.actor, sims)
    return worlds, sims, scores


def contacts(sim, score):
    """One side's observable short losses and long-run return in a simulated game."""
    recent = sim.history[-len(sim.prefix) :]
    own, enemy, senior, bombs = [0] * 3, [0] * 3, [0] * 3, [0] * 3
    for t, (away, _, _, outcome, rank, *_) in enumerate(recent[:13]):
        if outcome not in (1, 2, 3):
            continue
        lose = outcome == 3 or outcome == (1 if away else 2)
        take = outcome == 3 or not lose
        for k, depth in enumerate((2, 5, 13)):
            if t >= depth:
                continue
            own[k] += rank * lose
            enemy[k] += take
            senior[k] += int(lose and 5 <= rank <= 9)
            bombs[k] += int(lose and rank == 10)
    early = [(score - 0.5) * int(len(recent) <= d) for d in (5, 13, 25)]
    return (
        *own,
        *enemy,
        *senior,
        *bombs,
        *early,
        score,
        float(score == 1),
        float(score == 0),
    )


@torch.no_grad()
def inputs(base, v, q, sims, scores, *, whole=False):
    from junqi.search import price

    e = Evidence(v.history)
    g = Guard(v, e)
    rows = forecast(base.actor, v, e, g, whole=whole)
    priors = neural_prior(base.actor, v)
    if len(sims) != 2 * DRAWS:
        raise ValueError("incomplete trials")
    labels = [contacts(s, y) for s, y in zip(sims, scores, strict=True)]
    features = []
    for side, m in enumerate((q.old, q.new)):
        if any(s.prefix[0][1:3] != m for s in sims[side::2]):
            raise ValueError("different candidate")
        averages = [fsum(xs) / DRAWS for xs in zip(*labels[side::2], strict=True)]
        features.append(
            [
                *price.features(v, m),
                exposed(g, rows, m),
                priors[v.actions.index(m)],
                *averages,
            ]
        )
    return features


def judge(base, net, v, q, *, seed=INPUT_SEED, whole=False):
    _, sims, scores = sample(base, v, q, seed)
    return net.predict(inputs(base, v, q, sims, scores, whole=whole))


@dataclass(frozen=True)
class State:
    base: object
    used: bool = False


class Player:
    """One opportunity per game. Never replace a move within a 140 plan."""

    def __init__(self, base, net):
        self.actor, self.base, self.net = base.actor, base, net

    def select(self, v, q):
        from junqi.models.margin import MARGIN

        return judge(self.base, self.net, v, q)["paired"] > MARGIN

    @torch.no_grad()
    def step(self, own, seat, f, h, state=None):
        from junqi.envs.game import reconstruct, rotate
        from junqi.search import advance140

        state = state or State(advance140.State())
        raw, post = self.base.step(own, seat, f, h, state.base)
        if state.used:
            return raw, State(post, True)
        v = reconstruct(own, seat, f, h)
        q = propose(self.actor, v, rotate(raw, seat))
        if not q:
            return raw, State(post)
        if post == state.base == advance140.State() and self.select(v, q):
            return rotate(q.new, seat), State(post, True)
        return raw, State(post, True)


class RescuePlayer(Player):
    """Offline ablation: take the first screened rescue without a value model."""

    def __init__(self, base):
        super().__init__(base, None)

    def select(self, v, q):
        return True
