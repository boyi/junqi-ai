"""Apply a masked three-outcome critic to the frozen long-exit comparisons."""

import argparse
import json
from pathlib import Path

import torch

from junqi.envs.game import private_setup, reconstruct, rotate
from junqi.search import trade_value as critic
from scripts import exchange_eval as trial
from scripts import exchange_report as report


def check(base, models, own, f, h, q):
    actor = base.actor
    v = reconstruct(own, 0, f, h)
    if v.board[q.old[0]] == 9:
        return None
    pred = critic.forecast(actor, models, v, q)
    for b in trial.paired_reserve.sample(actor, base.base.nets, v):
        for args in trial.unchanged(v, b, f, h):
            if critic.forecast(actor, models, reconstruct(*args), q) != pred:
                raise ValueError("hidden ranks changed the forecast")
    return pred


def pairs(reach, reserve):
    with reach.open() as src:
        if not reserve:
            for line in src:
                yield json.loads(line), None
            return
        with reserve.open() as other:
            for a, b in zip(map(json.loads, src), map(json.loads, other), strict=True):
                if (a["group"], a["game"], a.get("at")) != (
                    b["group"],
                    b["game"],
                    b.get("at"),
                ) or (a.get("offer") == b.get("offer") and a != b):
                    raise ValueError("inconsistent trials")
                yield a, b


@torch.no_grad()
def run(paths, reach, folder, fresh, reserve):
    trial.ev.web.setup()
    base = trial.ev.web.player
    models = critic.value.restore(folder / "3.pt")
    player = critic.player(base, models, retry=bool(reserve))
    rows = []
    for g, (r, other) in zip(
        trial.source(paths, fresh), pairs(reach, reserve), strict=True
    ):
        cost = report.verify(g, r, True)
        if "at" not in r:
            rows.append((r, None))
            continue
        h, f = g["events"][: r["at"]], g["first"]
        own = private_setup(g["board"], 0)
        v = reconstruct(own, 0, f, h)
        q = critic.trade.propose(base.actor, v, tuple(r["offer"]["old"]), reach=True)
        if cost and other is not None and other["offer"] != r["offer"]:
            r = other
            cost = report.verify(g, r, False)
            q = critic.trade.propose(base.actor, v, q.old)
            print("alternate retreat", g["group"], g["game"], q.move)
        pred = check(base, models, own, f, h, q)
        if not cost and (not pred or pred.gain() <= critic.value.MARGIN):
            cost = "value"
        for seat in (0, 1):
            setup = own[::-1] if seat else own
            events = list(map(trial.reverse, h)) if seat else h
            m, s = player.step(setup, seat, f ^ seat, events, None)
            if (
                rotate(m, seat) != (q.old if cost else q.move)
                or not s.used
                or (s.plan is None) != bool(cost)
                or s.base != critic.active.State()
            ):
                raise ValueError("different forecast or commitment")
        print(
            g["group"],
            g["game"],
            r["base"],
            r["score"],
            cost,
            pred,
            pred.gain() if pred else None,
            flush=True,
        )
        rows.append((r, cost))
    report.report(rows, True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("reach", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--reserve", type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--fresh", action="store_true")
    mode.add_argument(
        "--fallback", dest="fresh", action="store_const", const="fallback"
    )
    run(**vars(p.parse_args()))
