"""Separate a lasting rescue from a loss delayed until the next reply."""

import argparse
import json
from pathlib import Path

from junqi.envs.game import reconstruct
from junqi.models.margin import MARGIN
from scripts import margin_audit as audit
from scripts import margin_gamescore as score
from scripts import margin_rows as rows
from scripts.replan_eval import summary


def two_turns(s, suffix):
    if len(suffix) < 4:
        return False
    v = reconstruct(s["own"], 0, s["first"], s["prefix"] + suffix[:2])
    return score.lost(v, suffix[2:])


def report(source, games, result, historical):
    groups = rows.scan.schedule.data.TEST if historical else rows.scan.schedule.TEST
    controls = rows.scan.games.source([games], True, groups)
    samples = []
    size = 0
    with source.open() as src, result.open() as estimates:
        for g, r, e in zip(
            controls, map(json.loads, src), map(json.loads, estimates), strict=True
        ):
            if any(g[k] != r[k] or r[k] != e[k] for k in ("group", "game")):
                raise ValueError("wrong schedule")
            size += 1
            if ("scores" in e) != ("other" in r):
                raise ValueError("missing decision")
            if "scores" not in e:
                continue
            if any(e[k] != r[k] for k in ("base", "other", "liability")):
                raise ValueError("different labels")
            v, q = rows.unpack(r)
            delayed = [
                two_turns(r["offer"], h)
                for h in (g["events"][len(v.history) :], r["suffix"])
            ]
            either = [a or b for a, b in zip(delayed, r["liability"], strict=True)]
            samples.append(
                dict(
                    **e,
                    either=either,
                    certain=audit.certain(v, q.old),
                    removed=not audit.certain(v, q.new),
                )
            )
    for name in ("all", "paired", "mlp", "repeat", "both"):

        def keep(e, name=name):
            if name == "all":
                return True
            if name == "mlp":
                return e["scores"]["mlp"] > MARGIN
            if name == "paired":
                return e["scores"]["paired"] > MARGIN
            repeat = e["alt"]["paired"] > MARGIN
            return repeat and (name == "repeat" or e["scores"]["paired"] > MARGIN)

        active = [e for e in samples if keep(e)]
        # Keep the complete four-game groups in the bootstrap. A game with
        # no intervention contributes zero change, not an unpaired win.
        delta = [0] * size
        for x in active:
            delta[x["game"] - 1] = int(x["either"][0]) - int(x["either"][1])
        print(
            name,
            len(active),
            "gain",
            sum(x["other"] - x["base"] for x in active),
            "immediate",
            [sum(e["liability"][i] for e in active) for i in range(2)],
            "through second",
            [sum(e["either"][i] for e in active) for i in range(2)],
            "prevented/introduced",
            [delta.count(1), delta.count(-1)],
            "pp interval",
            summary(delta, [0] * size, 4)["ci"],
            "certain",
            sum(e["certain"] for e in active),
            "cleared",
            sum(e["certain"] and e["removed"] for e in active),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("source", "games", "result"):
        p.add_argument(k, type=Path)
    p.add_argument("--historical", action="store_true")
    report(**vars(p.parse_args()))
