"""Check complete 184 games on earlier controls, plus independently played HQ swaps."""

import argparse
import json
from functools import partial
from pathlib import Path

from junqi.envs.game import private_setup, reconstruct
from junqi.search import flag_tempo as tempo
from scripts import mine_guard_rival, save_trial
from scripts.branch_audit import unchanged
from scripts.flag_location_rows import games, swap
from scripts.flag_signal_rows import opportunity


def selected(source, models):
    total = 0
    for g in source:
        total += 1
        item = opportunity(g)
        if item:
            v, old = item
            p = tempo.forecast(games.ev.web.player.actor, models, v, old)
            if p and p.agree:
                yield g
    print("records", total, flush=True)


def replay(job, *, models):
    g, swapped = job
    b, f = g["board"], g["first"]
    if swapped:
        b = swap(b)
    rival = g["key"][0] == "earlier" or g["group"] == "182"
    other = mine_guard_rival.Rival() if rival else games.ev.web.player
    h, y, *_ = games.verified(b, f, lambda: (save_trial.incumbent(), other))
    line, z, *_ = games.verified(
        b, f, lambda: (tempo.Player(save_trial.incumbent(), models), other)
    )
    row = {
        "key": g["key"],
        "swapped": swapped,
        "base": y,
        "score": z,
        "original": len(h),
        "length": len(line),
    }
    if h == line:
        return row
    t = next(k for k, (orig, new) in enumerate(zip(h, line)) if orig != new)
    old, new = tuple(h[t][1:3]), tuple(line[t][1:3])
    v = reconstruct(private_setup(b, 0), 0, f, h[:t])
    pred = tempo.forecast(games.ev.web.player.actor, models, v, old)
    if h[t][0] or not pred or not pred.agree or new != pred.move:
        raise ValueError("incorrect divergence")
    for army in (b, swap(b)):
        for args in unchanged(v, army, f, h[:t]):
            if (
                tempo.forecast(
                    games.ev.web.player.actor, models, reconstruct(*args), old
                )
                != pred
            ):
                raise ValueError("forecast used hidden information")
    return dict(
        row, ply=t, old=old, new=new, rank=v.board[old[0]], hit=b[new[1]] == -12
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("earlier", nargs=13, type=Path)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    games.ev.web.setup()
    models = tempo.load(".")
    with a.archive.open() as src:
        cases = list(selected(map(json.loads, src), models))
    source = (
        dict(g, key=["earlier", g["group"], g["game"], g["first"], 0])
        for g in mine_guard_rival.source(a.earlier)
    )
    cases.extend(selected(source, models))
    print("selected", len(cases), flush=True)
    jobs = [(g, swapped) for g in cases for swapped in (False, True)]
    games.write(a.output, a.workers, partial(replay, models=models), jobs)
