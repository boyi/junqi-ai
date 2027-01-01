"""Run the learned search decision on both seats and audit every other selector too."""

import argparse
import json
from functools import partial
from pathlib import Path
from time import process_time

from junqi.models import handoff as model
from junqi.search import handoff, handoff_forecast
from scripts import cost_trial, handoff_data, handoff_trial
from scripts import reexposure_games as games
from scripts import reexposure_match as match


def inputs(source, trials, forecasts):
    pairs = handoff_data.read([source], trials, forecasts, test=True)
    with trials.open() as f:
        for (r, info), g, row in zip(
            pairs, handoff_trial.source([source]), map(json.loads, f), strict=True
        ):
            if not info:
                continue
            if r.key[:3] != (g["group"], g["game"], g["side"]):
                raise ValueError("different reference")
            path, _ = cost_trial.line(g, row)
            # Only the referee gets the original board and the expected continuations.
            yield (r.key, r.features, info), g["board"], g["events"], path


def replay(job, *, heads):
    masked, board, original, alternative = job
    record = verify(masked, heads=heads)
    first = masked[2][1]
    base = games.ev.web.player

    def pair():
        return handoff_forecast.Learned(base, heads), base

    line, score, *_ = games.verified(board, first, pair)
    if line != (alternative if record["use"] else original):
        raise ValueError("full replay diverged from matched score")
    return dict(record, score=score)


def verify(job, *, heads):
    key, x, (v, f, h, q) = job
    expected = model.decisions(heads, x)
    base = games.ev.web.player
    seen = []

    class Audit(handoff_forecast.Learned):
        def evaluate(self, u, proposal):
            if u != v or proposal != q:
                raise ValueError("proposal depends on seat")
            seen.append(u)
            decisions = super().evaluate(u, proposal)
            if decisions != expected:
                raise ValueError("selector depends on hidden identities or seat")
            return decisions

    agent = Audit(base, heads)
    before = process_time()
    args = list(match.test_views(v, f, h))
    durations = []
    for inputs in args:
        t = process_time()
        match.verify_choice(
            agent,
            [inputs],
            None,
            (q.move if expected["search"] else q.old, handoff.State(decided=True)),
        )
        durations.append(process_time() - t)
    if len(seen) != 2:
        raise ValueError("missing decisions")
    return {
        "key": key,
        "use": expected["search"],
        "seconds": durations,
        "total": process_time() - before,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("trials", type=Path)
    p.add_argument("features", type=Path)
    p.add_argument("heads", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    fn = partial(replay, heads=json.loads(a.heads.read_text()))
    games.write(a.output, a.workers, fn, inputs(a.source, a.trials, a.features))
