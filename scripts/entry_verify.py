"""Independent reply coverage, compatible hidden armies and paired referees."""

import argparse
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from junqi._engine import Game

from junqi.challenge119 import reverse
from junqi.envs.game import private_setup, reconstruct, rotate
from junqi.models.entry_value import load
from junqi.search.evidence import Evidence
from junqi.search.sampling import supported
from scripts import entry_learning as fit
from scripts import entry_search as search
from scripts import intercept_check as audit

pairs, ev, play = search.pairs, search.ev, search.play
ck = audit.ck


def coverage(v, c):
    """Condition on the *observable* success of the attack via a new transcript."""
    i, j = c.attack
    s = ck.position(v)
    q = next(r for (_, _, out), r in ck.advance(s, c.attack) if out == 1)
    q.known = supported(Evidence((*v.history, (0, i, j, 1, 1, -1, -1))))
    replies = {k: rs for (k, dest), rs in ck.replies(q) if dest == j}
    sure = {k for k, rs in replies.items() if rs == q.known[k]}
    if set(c.possible) != set(replies) or set(c.certain) != sure:
        raise ValueError("incorrect recapture coverage")
    return len(replies)


def blind(base, net, v, c, x):
    known = ck.position(v).known
    choices = [k for k, rs in known.items() if len(rs) > 1]
    if not choices:
        return Counter(fixed=1)
    j = c.attack[1]
    cell = min(choices, key=lambda k: (k != j, k not in c.possible, k))
    h = list(map(play.p.event, v.history))
    expected = c.attack if net.accept(x) else c.wait
    count = Counter(substitutions=1, target=int(cell == j))
    for rank in (min(known[cell]), max(known[cell])):
        army = audit.rail.sample(v, cell, rank)
        for seat in (0, 1):
            b = [-r for r in reversed(army)] if seat else army
            first = h[0][0] ^ seat
            own = private_setup(b, seat)
            game = Game(b, first)
            events = []
            for e in h:
                y = game.step(rotate(e[1:3], seat))
                if tuple(reverse(y) if seat else y) != tuple(e):
                    raise ValueError("incompatible army")
                events.append(y)
            u = reconstruct(own, seat, first, events)
            if game.is_terminal() or u != v:
                raise ValueError("changed observation")
            offer = play.entry.accelerate(base.actor, u, c.wait)
            if offer != c or play.entry.features(base.actor, u, offer) != x:
                raise ValueError("changed inputs")
            # The first changed move can only arise with an empty base state.
            agent = play.Player(base, net.accept)
            a, state = agent.step(own, seat, first, events)
            if not state.considered or rotate(a, seat) != expected:
                raise ValueError("changed policy")
            count["rotations"] += 1
    return count


def validate(actor, v, c, rec, control, other, base, score):
    quiet = rec.get("quiet", True)
    direct, wait = (other, control) if quiet else (control, other)
    y, z = (score, base) if quiet else (base, score)
    x = play.entry.features(actor, v, c)
    if (
        json.loads(json.dumps(asdict(c))) != rec["offer"]
        or not np.allclose(rec["x"], x, rtol=1e-6, atol=1e-6)
        or direct[0][1:3] != list(c.attack)
        or wait[0][1:3] != list(c.wait)
        or rec["direct"] != pairs.labels(direct, y)
        or rec["wait"] != pairs.labels(wait, z)
        or rec["base"] != base
    ):
        raise ValueError("incorrect features, labels or pair")
    if rec["direct"][2] and direct[1][1] not in c.possible:
        raise ValueError("missed actual recapture")
    return x


@torch.no_grad()
def strong(folder, source, archive, runs, replay):
    net = load(folder / "joint.pt")
    actor = ev.web.player.actor
    counts = Counter()
    with source.open() as f:
        jobs = ev.data.jobs(archive, runs)
        for job, rec in zip(jobs, map(json.loads, f), strict=True):
            g, i, r, row = job
            if (g, i) != (rec["group"], rec["game"]):
                raise ValueError("wrong order")
            if "at" not in rec:
                if rec["score"] != rec["base"]:
                    raise ValueError("unexplained score")
                continue
            b, first = r["board"], r["first"]
            h, base = ev.baseline(r, row)
            t, v, c = next(pairs.scan(actor, private_setup(b, 0), first, h, True))
            line = h[:t] + rec["suffix"]
            y = ev.arena.result(b, first, line)
            if (t, h[t:], y) != (rec["at"], rec["control"], rec["score"]):
                raise ValueError("incorrect line")
            x = validate(actor, v, c, rec, h[t:], line[t:], base, y)
            s = ck.position(v)
            if not ck.safe(s, c.attack):
                raise ValueError("attack drops immediate defence")
            if play.p.holds(play.p.Defence(v), [c.wait], 2):
                if not audit.covers(s, c.attack, 2):
                    raise ValueError("lost promised defence")
                counts["two"] += 1
            counts.update(offers=1, sources=coverage(v, c))
            counts.update(blind(ev.web.player, net, v, c, x))
            if replay:
                result = search.play_both(b, first, net.accept)
                expected = (
                    (line, y, [(t, c.attack)])
                    if net.accept(x)
                    else (h, base, [(t, c.wait)])
                )
                if result != expected:
                    raise ValueError("forecast decision was not executable")
                counts["replayed"] += 1
            print(g, i, t + 1, round(net.forecast(x).gap, 4), flush=True)
    print(dict(counts))


@torch.no_grad()
def fast(folder, inputs, split):
    actor = ev.web.player.actor
    for mode in ("early", "delay"):
        rows = iter(fit.read(folder, mode, split))
        counts = Counter()
        for jobs, quiet in pairs.groups(inputs, split, mode == "early"):
            branches = []
            selected = []
            for i, r in jobs:
                rec = next(rows)
                b, h, first = r["initial"], r["events"], r["first"]
                y = ev.arena.result(b, first, h)
                hit = next(
                    pairs.scan(actor, private_setup(b, 0), first, h, quiet), None
                )
                if i != rec["game"] or y != rec["base"] or bool(hit) != ("at" in rec):
                    raise ValueError("incorrect sample")
                if not hit:
                    continue
                t, v, c = hit
                if t != rec["at"]:
                    raise ValueError("wrong opportunity")
                z = ev.arena.result(b, first, h[:t] + rec["suffix"])
                validate(actor, v, c, rec, h[t:], rec["suffix"], y, z)
                counts.update(offers=1, sources=coverage(v, c))
                for m, line, score in (
                    (tuple(h[t][1:3]), h[t:], y),
                    (tuple(rec["suffix"][0][1:3]), rec["suffix"], z),
                ):
                    for seat in (0, 1):
                        branches.append(pairs.Branch(b, first, h[:t], m, seat))
                        selected.append((line, score))
            pairs.finish(actor, branches)
            for s, expected in zip(branches, selected, strict=True):
                if s.result() != expected:
                    raise ValueError("fast replay disagrees")
                counts["replays"] += 1
        print(mode, dict(counts), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    modes = p.add_mutually_exclusive_group(required=True)
    modes.add_argument("--fast", type=Path)
    modes.add_argument("--strong", type=Path)
    p.add_argument("--split", choices=tuple(pairs.POOLS), default="held")
    p.add_argument("--archive", nargs=3, action="append", default=[])
    p.add_argument("--runs", nargs=2, action="append", default=[])
    p.add_argument("--replay", action="store_true")
    args = p.parse_args()
    ev.web.setup()
    if args.fast:
        fast(args.folder, args.fast, args.split)
    else:
        strong(args.folder, args.strong, args.archive, args.runs, args.replay)
