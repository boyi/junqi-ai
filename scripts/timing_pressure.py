"""Check protecting a possible flag attack on a separate set of openings."""

import argparse
import json
from pathlib import Path

from junqi.envs.game import private_setup, reconstruct
from junqi.search import rail_pressure
from scripts import timing_report as report

data = report.data


def choose(model, actor, c, prior):
    return model.accept(
        "timing", report.timing.features(actor, c), prior
    ) and not rail_pressure.preserve(c.root, c.old, c.signals)


def decision(model, own, first, h, row):
    key = ""
    for _ in range(2):
        node = row["nodes"].get(key)
        if node is None:
            break
        take = model.accept("timing", node["x"], key)
        if take and node["old"][1] in (6, 8):
            parent = data.path(h, row, key + "0") if key else h
            v = reconstruct(own, 0, first, parent[: node["at"]])
            risks = [report.timing.Risk(**q) for q in node["signals"]]
            take = not rail_pressure.preserve(v, tuple(node["old"]), risks)
        key += "1" if take else "0"
    return key.ljust(2, "0")


def compare(items, model, width):
    base = []
    learned = []
    kept = []
    switches = []
    rail = 0
    for (g, i, _, r), row in items:
        own = private_setup(r["board"], 0)
        h = r["events"]
        old = model.decide("timing", row["nodes"])
        new = decision(model, own, r["first"], h, row)
        base.append(row["base"])
        learned.append(data.outcome(row, old))
        kept.append(data.outcome(row, new))
        rail += report.rail_loss(own, r["first"], data.path(h, row, new))
        if new != old:
            switches.append([g, i, old, new, learned[-1], kept[-1]])
    result = {
        "switches": switches,
        "rail": rail,
        "wdl": [kept.count(x) for x in (1, 0.5, 0)],
    }
    if width:
        result["vs_timing"] = report.arena.replan_eval.summary(kept, learned, width)
        result["vs_original"] = report.arena.replan_eval.summary(kept, base, width)
    return result


def independent(seen):
    other = []
    ev = report.arena.ev
    for seed, n in ((4500122, 2048), (4500136, 1024)):
        other.append(
            set().union(
                *(
                    report.layout(b)
                    for block in data.plain.gate_positions.pairs(seed, n)
                    for b in block
                )
            )
        )
    strong = set().union(
        *(report.layout(b) for _, _, b, _ in ev.fresh.schedule(ev.POOLS, 4501136, 48))
    )
    report.separate(*other, strong, seen)


def run(fit, source, output, runs, known, reserve, workers):
    if bool(runs) == bool(reserve) or known and not runs:
        raise ValueError("choose one dataset")
    report.arena.search.setup()
    model = report.rd.Policy.load(json.loads(fit.read_text())["model"])
    result = {}
    if reserve:
        items = list(report.quick(reserve, source, 4502136, 1024))
        rows, audit, seen = report.checked(items, workers)
        independent(seen)
        result["fixed"] = report.summary(rows, audit, model, 2)
        report.show("reserve", result["fixed"])
        width = 2
    else:
        items = list(report.strong(runs, source, known))
        if not known and [g for g, _ in runs] != ["136"]:
            raise ValueError("expected 136")
        width = None if known else 4
    result["attack"] = compare(items, model, width)
    print(result["attack"], flush=True)
    with output.open("x") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("fit", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--run", dest="runs", action="append", nargs=2)
    p.add_argument("--known", action="store_true")
    p.add_argument("--reserve", type=Path)
    p.add_argument("--workers", type=int, default=3)
    run(**vars(p.parse_args()))
