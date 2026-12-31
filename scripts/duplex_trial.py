"""Evaluate the joint critic on the very same forecasts as outlook_trial."""

import argparse
from pathlib import Path

import torch

from junqi.envs.game import rotate
from junqi.models.duplex import DuplexPlayer, estimate
from junqi.search.outlook import DRAWS, SEED, branch, draws
from junqi.search.response import decide
from junqi.training.branches import decision
from junqi.training.storage import append, records
from scripts.after_rows import grouped
from scripts.hq_trial import scores
from scripts.recall_trial import report, verify


def pair(agent, v, z):
    a = tuple(z["old"])
    m = tuple(z["proposal"]["move"])
    worlds = draws(agent.actor, agent.nets, v, a, DRAWS, SEED)
    rows, weights = [], []
    for (r, w, b), p in zip(worlds, z["pairs"], strict=True):
        if p["rank"] != r or p["mass"] != w:
            raise ValueError("inconsistent sampled identity")
        weights.append(w)
        for action, events in zip((a, m), p["lines"], strict=True):
            # Only reuse responses from masked simulations, never referee continuations.
            def reply(u, events=events):
                move = rotate(events[1][1:3], 1)
                if move not in u.actions:
                    raise ValueError("illegal sampled reply")
                return move

            row, trace = branch(b, v, action, reply)
            if trace != tuple(map(tuple, events)):
                raise ValueError("inconsistent reply trace")
            rows.append(row)
    return estimate(agent.critic, rows, weights)


def run(base, ranking, weights, critic, sources, forecasts, output, validate):
    torch.set_num_threads(1)
    agent = DuplexPlayer(base, ranking, weights, critic)
    schemes = ("061", "protected", "strict", "blend", "duplex")
    totals = {k: [] for k in schemes}

    def policy(v, _):
        return agent.forecast(
            v, *decide(agent.actor, agent.rankers, agent.nets, v, False)
        )

    output.touch(exist_ok=False)
    for (n, row), rec in zip(grouped(sources), records(forecasts), strict=True):
        if n != rec["layout"] or row["key"] != rec["key"]:
            raise ValueError("wrong layout")
        for k, series in totals.items():
            series.append(scores(row, {"games": []}, k))
        for z in rec["roots"]:
            if "protected" not in z["modes"]:
                continue
            f, p = z["first"], z["side"]
            v = decision(row["pair"][f], z["t"])
            delta, pts = pair(agent, v, z)
            if validate:
                if policy(v, None) != delta:
                    raise ValueError("forecast mismatch")
                verify(v, None, delta, policy=policy)
            if delta > 0:
                z["modes"].append("duplex")
            z["joint"] = delta
            z["estimates"] = pts
            for k in schemes:
                if k in z["modes"]:
                    totals[k][-1][2 * p + f] = z["scores"][1]
        append(output, [rec])
    if not totals["061"]:
        raise ValueError("empty trial")
    for k in schemes[:-1]:
        report(totals[k], totals["duplex"], labels=(k, "duplex"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("base", "ranking", "weights", "critic", "forecasts", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("--sources", nargs="+", type=Path, required=True)
    p.add_argument("--validate", action="store_true")
    run(**vars(p.parse_args()))
