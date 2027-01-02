"""Paired play against 191, with exact seat, branch and hidden-input checks."""

import argparse
from copy import deepcopy
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

from junqi.models import delta209
from junqi.models.flag_signal import draws
from junqi.search import timing210 as policy
from junqi.search.evidence import Evidence
from junqi.search.opening_vote import mirror
from junqi.search.protect209 import Protected
from junqi.search.reflection import action
from scripts import archive204, field210, fit210
from scripts.branch_audit import unchanged
from scripts.fresh198 import games, player
from scripts.last192 import ending


@lru_cache(maxsize=1)
def weights(old, new):
    return delta209.load(old), fit210.load(new)


class Cached:
    """Reuse 191 steps only within a single job and role, never across seats.

    Match plans are explicit arguments. Keep snapshots so neither a later
    controller nor a later update to the public events can modify an entry.
    """

    def __init__(self, agent):
        self.agent = agent
        self.actor = agent.actor
        self.seen = {}

    def step(self, own, seat, first, history, pending=None):
        key = tuple(own), seat, first, tuple(map(tuple, history))
        if key in self.seen:
            previous, result = self.seen[key]
            if previous == pending:
                return deepcopy(result)
        answer = self.agent.step(own, seat, first, history, pending)
        self.seen[key] = deepcopy((pending, answer))
        return answer


class Compared(policy.Player):
    """Check the fast control against 209 including plan and veto semantics."""

    def __init__(self, base, nets):
        super().__init__(base, nets, "prior")
        self.original = Protected(base, nets[0])

    def step(self, *args):
        result = super().step(*args)
        if self.original.step(*args) != result:
            raise ValueError("209 control or plan changed")
        change = self.original.trial.change
        if self.record is None:
            if change is not None:
                raise ValueError("missing 209 intervention")
        else:
            k, old, d = self.record
            if (
                change is None
                or change[:2] != (k, old)
                or change[2].move != d.move
                or change[2].gain != d.prior
                or self.original.vetoed != d.protected
            ):
                raise ValueError("different 209 proposal")
        return result


def screen(job, nets):
    _, b, f, h, _ = job
    out = {}
    for k, v, old in archive204.decisions(b, f, h):
        if d := policy.assess(player().actor, nets, v, old):
            out[k] = d
    return out


def offers(proposals):
    return [{"ply": k + 1, **asdict(d)} for k, d in proposals.items()]


def substitute(job, k, old, d, nets):
    _, b, f, h, _ = job
    v = next(v for t, v, _ in archive204.decisions(b, f, h) if t == k)
    actor = player().actor
    if policy.assess(actor, nets, mirror(v), action(old)) != d.reflected():
        raise ValueError("asymmetric assessment")
    tokens = tuple(Evidence(v.history).at.values())
    profiles = set()
    for army in (b, *draws(v, 8, 21000 + k)):
        profile = tuple(army[i] for i in tokens)
        if profile in profiles:
            continue
        profiles.add(profile)
        for args in unchanged(v, army, f, h[:k]):
            obs = policy.reconstruct(*args)
            if policy.assess(actor, nets, obs, old) != d:
                raise ValueError("hidden army or seat changed assessment")
        if len(profiles) == 3:
            break
    return len(profiles) - 1


def play(job, nets, pool, mode, agents):
    key, b, first, h, y = job
    if not any(d.qualifies(mode) for d in pool.values()):
        return {"score": y, "ran": False}

    def make():
        agent = (
            Compared(agents[0], nets)
            if mode == "prior"
            else policy.Player(agents[0], nets, mode)
        )
        return agent, agents[1]

    line, z, left, right = games.verified(b, first, make)
    record = left[0].record
    if record != right[0].record:
        raise ValueError("record changed on seat swap")
    result = {"score": z, "ran": True}
    if record is not None:
        k, old, proposal = record
        if (
            h[:k] != line[:k]
            or old != tuple(h[k][1:3])
            or pool.get(k) != proposal
            or not proposal.qualifies(mode)
        ):
            raise ValueError("wrong proposal or divergence")
        result.update(ply=k + 1, profiles=substitute(job, k, old, proposal, nets))
        if proposal.use(mode):
            if tuple(line[k][1:3]) != proposal.move or proposal.move == old:
                raise ValueError("wrong action")
            result.update(tail=line[k:], end=ending(b, first, line))
            print(mode, key, k + 1, y, z, flush=True)
            return result
    if line != h or z != y:
        raise ValueError("failed to restore reference")
    return result


def run(item):
    job, old, new, reuse = item
    agents = [Cached(player()) if reuse else player() for _ in range(2)]
    nets = weights(old, new)
    pool = screen(job, nets)
    return {
        "key": job[0],
        "base": job[-1],
        "offers": offers(pool),
        **{mode: play(job, nets, pool, mode, agents) for mode in policy.MODES},
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("old", type=Path)
    p.add_argument("new", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--dev", action="store_true")
    p.add_argument("--reuse", action="store_true")
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    jobs = [(job, a.old, a.new, a.reuse) for job in field210.source(a.source, a.dev)]
    games.write(a.out, a.workers, run, jobs)
