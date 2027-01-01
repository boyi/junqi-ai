"""Post-hoc diagnostics. Can the defender take back after a senior is captured?"""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from junqi._engine import moves

from junqi.envs.game import private_setup, reconstruct
from junqi.search import rival_draws as sim
from scripts import partition_check as ck
from scripts import rival_eval as trial

ev = trial.ev


def captures(v, m):
    """Outright losses only. A trade (including a bomb) leaves no captor."""
    _, s = next(ck.advance(ck.position(v), m))
    out = {}
    for (i, j), ranks in ck.replies(s):
        if not 7 <= s.board[j] <= 8:
            continue
        for key, z in ck.advance(s, (i, j), ranks):
            if key[2] == 1:
                # The same public reply must cover all winning attacker ranks.
                out[key] = any(
                    b == j and z.board[a] >= max(z.known[j])
                    for a, b in moves(z.board, 0)
                )
    return out


def compare(job):
    r, row = job
    t = row["at"]
    h = r["events"]
    v = reconstruct(private_setup(r["board"], 0), 0, r["first"], h[:t])
    lines = h[t:], row["suffix"]
    choices = [tuple(line[0][1:3]) for line in lines]
    outcomes = [captures(v, m) for m in choices]
    draws = list(sim.responses(ev.web.player.actor, v, choices, verify=True))
    stats = []
    for i, (m, book, line) in enumerate(zip(choices, outcomes, lines, strict=True)):
        b, a, joint = trial.guard.distribution(ev.web.player.actor, trial.model, v, m)
        p = sum(
            float(joint[n, b[j] : 9].sum())
            for n, (k, j) in enumerate(a)
            if (k, j, 1) in book
        )
        obs = tuple(line[1][1:4]) if len(line) > 1 else None
        win = obs in book
        votes = sum(pair[i] in book for pair in draws)
        counter = bool(
            win and len(line) > 2 and line[2][2] == obs[1] and line[2][3] in (1, 3)
        )
        stats.append(
            {
                "loss": win,
                "recapturable": book.get(obs, False),
                "taken_back": counter,
                "net": p,
                "matched": votes / len(draws),
            }
        )
    target = row["screen"]["target"]
    hits = [cover for (_, j, _), cover in outcomes[0].items() if j == target]
    return {
        "group": r["group"],
        "game": r["game"],
        "arms": stats,
        "covered": bool(hits and all(hits)),
        "delta": row["score"] - row["base"],
    }


def cases(source, report, parts):
    with report.open() as f:
        for (_, r), q in zip(
            trial.data.records(source, parts), map(json.loads, f), strict=True
        ):
            if (q["group"], q["game"], q["base"]) != (
                r["group"],
                r["game"],
                r["score"],
            ):
                raise ValueError("wrong control")
            if "at" in q:
                yield r, q


def run(folder, source, report, output, parts, workers):
    with (
        output.open("x") as out,
        ProcessPoolExecutor(
            workers, initializer=trial.setup, initargs=(folder,)
        ) as pool,
    ):
        rows = []
        for row in pool.map(compare, cases(source, report, parts)):
            print(json.dumps(row, separators=(",", ":")), file=out, flush=True)
            rows.append(row)
    for i in range(2):
        arms = [q["arms"][i] for q in rows]
        if arms:
            print(
                i,
                len(arms),
                Counter(
                    k
                    for a in arms
                    for k in ("loss", "recapturable", "taken_back")
                    if a[k]
                ),
            )
            for k in ("net", "matched"):
                print(
                    k,
                    sum(a[k] for a in arms) / len(arms),
                    sum((a["loss"] - a[k]) ** 2 for a in arms) / len(arms),
                )
    for cover in (False, True):
        delta = [q["delta"] for q in rows if q["covered"] == cover]
        print("covered", cover, len(delta), sum(delta))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for field in ("folder", "source", "report", "output"):
        p.add_argument(field, type=Path)
    p.add_argument("parts", nargs="+", choices=tuple(trial.data.SPLITS))
    p.add_argument("--workers", type=int, default=2)
    run(**vars(p.parse_args()))
