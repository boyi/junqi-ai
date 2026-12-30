"""Independently challenge a protected capture with rank pairs and engine replay."""

import argparse
from collections import Counter
from pathlib import Path

from junqi.envs.game import rotate
from junqi.search.evidence import Evidence
from junqi.search.paired_reply import check
from junqi.search.protected import capture_safe
from junqi.search.sampling import match, opening
from junqi.search.tree import Simulation
from junqi.training.branches import decision
from junqi.training.storage import records
from scripts.convert_trial import AFTER, PROTECTED
from scripts.deadline_pairs import inputs


def witness(v, evidence, fixes):
    """Find a full compatible opening for the specified current identities."""
    options = evidence.options.copy()
    for cell, rank in fixes.items():
        token = evidence.at[cell]
        if rank not in options[token]:
            return None
        options[token] = {rank}
    try:
        ranks = match(options, sorted(options, key=lambda i: len(options[i])))
    except ValueError:
        return None
    board = opening(v)
    for t, r in ranks.items():
        board[t] = -r
    sim = Simulation(board, v.history)
    if sim.game.is_terminal() or sim.decision() != v:
        raise ValueError("invalid witness")
    return sim


def challenge(v, action):
    """Try every target rank, then every possible source/rank for recapture.

    Only the two fixed ranks and occupancy matter to the two combats. Check
    legality and outcomes with the referee, without using the policy's rank
    support calculation, combat table or per-source geometry test.
    """
    check(v)
    dst = action[1]
    if action not in v.actions or v.board[dst] != -13:
        raise ValueError("expected a masked attack")
    ev = Evidence(v.history)
    stats = Counter()
    for rank in sorted(ev.options[ev.at[dst]]):
        sim = witness(v, ev, {dst: rank})
        if sim is None:
            continue
        stats["targets"] += 1
        sim.move(action)
        outcome = sim.prefix[0][3]
        if outcome == 2:
            stats["loss"] += 1
        elif outcome == 1:
            for src, token in ev.at.items():
                if src == dst:
                    continue
                for other in sorted(ev.options[token]):
                    if other > 10:
                        continue
                    pair = witness(v, ev, {dst: rank, src: other})
                    if pair is None:
                        continue
                    stats["pairs"] += 1
                    pair.move(action)
                    if pair.game.is_terminal():
                        continue
                    reply = rotate((src, dst), 1)
                    if reply in pair.decision().actions:
                        pair.move(reply)
                        if pair.prefix[1][3] in (1, 3):
                            stats["retake"] += 1
        elif outcome != 3:
            raise ValueError("expected a non-flag target")
    if not stats["targets"]:
        raise ValueError("empty rank support")
    return stats


def audit(sources, archive):
    base = (r for path in sources for r in inputs(path))
    total = Counter()
    for row, out in zip(base, records(archive), strict=True):
        if row["key"] != out["key"] or out.get("policy") not in ("092", "093"):
            raise ValueError("wrong layout or policy group")
        for g in out["games"]:
            if g["mode"] not in (AFTER if out["policy"] == "093" else PROTECTED):
                raise ValueError("unknown policy")
            r = row["pair"][g["first"]]
            t = g["changes"][0]["t"]
            v = decision(r, t)
            p = g["side"]
            b = r["initial"]
            sim = Simulation([-x for x in b[::-1]] if p else b, v.history)
            pending = {x["t"]: tuple(x["move"]) for x in g["changes"]}
            if len(pending) != len(g["changes"]):
                raise ValueError("duplicate replacement")
            for k, event in enumerate(g["line"]["events"], t):
                move = rotate(event[1:3], event[0])
                if k in pending:
                    if event[0] or pending.pop(k) != move:
                        raise ValueError("wrong proposed move")
                    u = sim.decision()
                    c = challenge(u, move)
                    if c["loss"] or c["retake"] or not capture_safe(u, move):
                        raise ValueError("unsafe conversion")
                    total.update(c)
                    total["checked"] += 1
                sim.move(move)
                if list(sim.prefix[-1]) != event:
                    raise ValueError("event mismatch")
            if pending or not sim.game.is_terminal():
                raise ValueError("incomplete suffix")
    print(dict(total))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("sources", nargs="+", type=Path)
    parser.add_argument("archive", type=Path)
    audit(**vars(parser.parse_args()))
