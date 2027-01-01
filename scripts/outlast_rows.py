"""Audit the public decision, the two-mover guarantee and the paired scores."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import torch

from junqi.envs.game import BASES, private_setup, reconstruct
from junqi.models import outlast as value
from junqi.search.evidence import combat
from scripts import active_check as check
from scripts import outlast_eval as trial
from scripts import rail_check
from scripts import rival_eval as rival
from scripts.branch_audit import unchanged

policy, ev, ck = trial.policy, trial.ev, check.ck


def public_risk(s, old):
    _, b = next(ck.advance(s, old))
    support = dict(ck.replies(b))
    danger = {
        (i, j, rank)
        for (i, j), ranks in support.items()
        if j not in BASES and 1 <= b.board[j] <= 10
        for rank in ranks
        if combat(rank, b.board[j]) in (1, 3)
    }
    return support, danger


def hazards(actor, v, q, x, s):
    support, danger = public_risk(s, q.old)
    if (
        not danger
        or danger != policy.hazards(v, q.old, s.known)
        or public_risk(s, q.move)[1]
    ):
        raise ValueError("inconsistent exposure")
    _, actions, mass = value.contacts(actor, rival.model, v, q)
    if set(actions) != set(support) or len(actions) != len(support):
        raise ValueError("inconsistent actions")
    total = risk = 0.0
    for (i, j), row in zip(actions, mass.tolist(), strict=True):
        for rank, w in enumerate(row, 1):
            if rank not in support[i, j] and w:
                raise ValueError("impossible identity")
            total += w
            if (i, j, rank) in danger:
                risk += w
    if abs(total - 1) > 1e-5 or abs(risk - x[0]) > 1e-5:
        raise ValueError("inconsistent mass")
    return danger


def blind(actor, v, q, x, first, h, s, danger):
    # Prefer an ambiguous source of an immediate attack. If fixed, vary
    # another unknown token. The referee sees the replacement, the model cannot.
    targets = {i for i, _, _ in danger}
    i = max(s.known, key=lambda k: (len(s.known[k]) > 1, k in targets, len(s.known[k])))
    count = 0
    for rank in sorted({min(s.known[i]), max(s.known[i])}):
        army = rail_check.sample(v, i, rank)
        for args in unchanged(v, army, first, h):
            u = reconstruct(*args)
            found = policy.propose(actor, u, q.old)
            if found != q or value.encode(actor, rival.model, u, found) != x:
                raise ValueError("hidden assignment changed decision")
            count += 1
    return count


def verify_plan(v, q, initial, first, h, t, plan):
    limit = 6 if q.extra else 4
    if plan != [[k, h[k][1:3]] for k in range(t, min(t + limit, len(h)), 2)]:
        raise ValueError("incomplete plan")
    s = ck.position(v)
    proof = check.certify(s, q.move, 2, extra=q.extra)
    if proof is None:
        raise ValueError("failed two-round proof")
    if len(plan) >= 2:
        u = reconstruct(initial, 0, first, h[: t + 2])
        if check.certify(ck.position(u), tuple(plan[1][1]), 1, extra=q.extra) is None:
            raise ValueError("unproven follow-up")
    if len(plan) == 3:
        u = reconstruct(initial, 0, first, h[: t + 4])
        if not ck.safe(ck.position(u), tuple(plan[2][1])):
            raise ValueError("unproven final defence")
    return proof


def valid(row, game, h):
    return ev.arena.result(game["board"], game["first"], h) == row


@torch.no_grad()
def build(job):
    game, r = job
    g, i, b, f, h, y = (
        game[k] for k in ("group", "game", "board", "first", "events", "score")
    )
    if (r["group"], r["game"], r["base"]) != (g, i, y) or not valid(y, game, h):
        raise ValueError("mixed controls")
    out = {"group": g, "game": i, "base": y}
    actor = ev.web.player.actor
    own = private_setup(b, 0)
    start = trial.scan(own, f, h)
    if start != r.get("start"):
        raise ValueError("missed earlier decision")
    if "at" not in r:
        if "score" in r or "suffix" in r:
            raise ValueError("unexplained outcome")
        if start is not None:
            out["pending"] = True
        return out
    t = r["at"]
    if start is None or start > t or h[t][0]:
        raise ValueError("wrong decision point")
    prefix = h[:t]
    v = reconstruct(own, 0, f, prefix)
    q = policy.propose(actor, v, tuple(h[t][1:3]))
    if not q or json.loads(json.dumps(asdict(q))) != r["offer"]:
        raise ValueError("wrong offer")
    x = value.encode(actor, rival.model, v, q)
    s = ck.position(v)
    danger = hazards(actor, v, q, x, s)
    views = blind(actor, v, q, x, f, prefix, s, danger)

    # Only now read the two continuations to calculate labels and audit results.
    suffix, score = r["suffix"], r["score"]
    alt = prefix + suffix
    if (
        suffix[0] != [0, *q.move, 0, -1, -1]
        or not valid(score, game, alt)
        or ev.mobility(own, f, h, t) != r["before"]
        or ev.mobility(own, f, alt, t) != r["after"]
        or check.depleted(r["after"], suffix, score)
    ):
        raise ValueError("bad continuation")
    proof = verify_plan(v, q, own, f, alt, t, r["plan"])
    reply = h[t + 1] if t + 1 < len(h) else None
    taken = bool(
        reply
        and reply[3] in (1, 3)
        and any((a, z) == tuple(reply[1:3]) for a, z, _ in danger)
    )
    out.update(
        at=t,
        x=x,
        score=score,
        views=views,
        replies=[proof[2], proof[1]],
        depleted=check.depleted(r["before"], h[t:], y),
        taken=taken,
    )
    return out


def run(folder, source, pairs, output, workers):
    with (
        source.open() as a,
        pairs.open() as b,
        output.open("x") as out,
        ProcessPoolExecutor(
            workers, initializer=rival.setup, initargs=(folder,)
        ) as pool,
    ):
        jobs = zip(map(json.loads, a), map(json.loads, b), strict=True)
        for i, r in enumerate(pool.map(build, jobs), 1):
            print(json.dumps(r, separators=(",", ":")), file=out, flush=True)
            if i % 128 == 0:
                print(i, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("folder", "source", "pairs", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=2)
    run(**vars(p.parse_args()))
