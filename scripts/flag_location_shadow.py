"""On the authorized server only. Emit counts, never private records or moves."""

import argparse
from collections import Counter
from pathlib import Path

from scripts import flag_location_trial as trial
from scripts.reexposure_audit import human


def summarize(records, actor, model):
    result = Counter()
    for b, f, h in records:
        result["games"] += 1
        for side, label in enumerate(("computer", "human")):
            board, first, line = trial.games.orient(b, f, h, side)
            g = {"board": board, "events": line, "first": first}
            for _, v, move in trial.data.probe(g):
                result[label + "_probes"] += 1
                if not side and trial.plan.propose(actor, model, v, move):
                    result["possible_changes"] += 1
                # Count an actual flag capture only after the proposed decision.
                if board[move[1]] == -12:
                    result[label + "_hits"] += 1
    return dict(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    a = p.parse_args()
    trial.games.ev.web.setup()
    print(summarize(human(a.folder), trial.games.ev.web.player.actor, trial.load()))
