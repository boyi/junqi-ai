"""Independently enumerate enemy rail replies, then score the two played lines."""

import argparse
import json
from collections import Counter
from pathlib import Path

from junqi.envs.game import private_setup, reconstruct
from scripts import branch_block as block
from scripts import branch_defence as trial
from scripts import partition_check as ck

ev = trial.ev


def audit(b, first, h, row, full):
    t = row["at"]
    old = tuple(h[t][1:3])
    v = reconstruct(private_setup(b, 0), 0, first, h[:t])
    data = row["cut"]
    q = trial.cut.Cut(tuple(data["move"]), tuple(data["sources"]), data["depth"])
    s = ck.position(v)
    gate = h[t - 1][2]
    if v.board[q.move[1]] or not trial.cut.targets(v) or q.move not in v.actions:
        raise ValueError("not a quiet defence of the mine")

    def sources(state):
        return {i for (i, j), rs in ck.replies(state) if j == gate and 1 in rs}

    occupied = s.board.copy()
    occupied[h[t - 1][1]] = -11  # immobile placeholder for the former blocker
    before = ck.State(occupied, s.known, s.quiet)
    prior = sources(s) - sources(before)
    if prior != set(q.sources) or not prior:
        raise ValueError("not a newly opened route")
    for _, after in ck.advance(s, q.move):
        if sources(after):
            raise ValueError("incomplete cut")
    line = h[:t] + row["suffix"]
    if (
        tuple(line[t][1:3]) != q.move
        or ev.arena.result(b, first, line) != row["score"]
        or ev.arena.result(b, first, h) != row["base"]
    ):
        raise ValueError("invalid score")
    stats = Counter(cuts=1, sources=len(prior))
    if full:
        found = trial.first_cut(b, first, h)
        if found != (t, q) or h[t:] != row["control"]:
            raise ValueError("wrong proposal")
        stats.update(block.inspect(v, first, h[:t], old, q))
    # Only now count actual engineer presence. No selection uses this label.
    at = ck.Evidence(v.history).at
    label = "engineer" if any(b[at[i]] == -1 for i in prior) else "other"
    stats[label] += 1
    stats[label + "_diff"] += row["score"] - row["base"]
    return stats


def run(source, fast, archive, runs):
    counts = Counter()
    if fast:
        path, seed, n = fast
        jobs = trial.pairs.paired.intent_plain.jobs(Path(path), int(n), int(seed))
    else:
        ev.web.setup()
        jobs = ev.data.jobs(archive, runs)
    with source.open() as f:
        for job, row in zip(jobs, map(json.loads, f), strict=True):
            counts["games"] += 1
            if (
                job[0] != row["game"]
                if fast
                else job[:2] != (row["group"], row["game"])
            ):
                raise ValueError("misaligned control")
            if "cut" not in row:
                continue
            if fast:
                r = job[1]
                b, h = r["initial"], r["events"]
            else:
                _, _, r, arc = job
                b = r["board"]
                h, _ = ev.baseline(r, arc)
            counts.update(audit(b, r["first"], h, row, not fast))
    if fast and counts["games"] != 2 * int(n):
        raise ValueError("missing games")
    print(dict(counts))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("--fast", nargs=3)
    trial.inputs(p)
    run(**vars(p.parse_args()))
