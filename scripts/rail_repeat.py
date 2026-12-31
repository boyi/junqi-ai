"""Compare a single intervention with rolling protection after filtering."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from junqi.envs.game import private_setup, reconstruct
from scripts import partition_study as panel
from scripts import partition_window as window
from scripts import rail_filter, rail_report, rail_study
from scripts.continuation_study import cell
from scripts.rail_eval import pe, rail

verify = rail_report.verify


def extended_line(job, actor, own, branch):
    # Before any extension, the two controllers are identical. A different
    # proposal is necessary but not sufficient (there may be an active plan).
    r = job[-1]
    h = verify.path(r, branch)
    t = branch["at"]
    for k in range(t + 2, min(t + 10, len(h)), 2):
        v = reconstruct(own, 0, r["first"], h[:k])
        old = tuple(h[k][1:3])
        if window.extend(actor, v, old) != old:
            result = window.compare(job, mode="joint", strategy=rail_filter.Screened)
            return json.loads(json.dumps(result))
    return {**branch, "adjustments": []}


@torch.no_grad()
def item(job):
    (g, i, version, r), row = job
    early = row["trials"].get("joint")
    if not early:
        return
    actor = pe.controller(version).actor
    own = private_setup(r["board"], 0)
    offers = pe.screen(actor, own, r["first"], r["events"], strategy=rail)
    rail_report.earliest(version, r, offers, "joint", early)
    branch = rail_filter.reconsider(version, r, actor, offers, early)
    if not branch:
        return
    start = early["at"]
    t = branch["at"]
    c = offers[t]
    verify.verify_response(actor, own, r, c, branch)
    extended = extended_line(job[0], actor, own, branch)
    if extended.get("at") != t:
        raise ValueError("different decision")
    verify.verify_window(actor, own, r, branch, extended)
    lines = []
    for d in (None, early, branch, extended):
        h = verify.path(r, d)
        score = verify.score(r, h)
        if (
            score != (d["score"] if d else r["score"])
            or (d and tuple(h[d["at"]][1:3]) != offers[d["at"]].move)
            or h[:start] != r["events"][:start]
        ):
            raise ValueError("wrong line or score")
        lines.append({"moves": h, "score": score})
    note = f"主版第 {start + 1} 手封路。过滤低权重后，第 {t + 1} 手从 {cell(c.move[0])} 走到 {cell(c.move[1])}。"
    changes = window.chains(lines[3]["moves"], extended["adjustments"])
    if changes:
        for k in (2, 3):
            audit = rail_report.ending(actor, r, lines[k]["moves"])
            print(
                "audit", g, i, k, audit["rail_loss"], audit["short_games"], flush=True
            )
        first = min(changes)
        v = reconstruct(own, 0, r["first"], lines[3]["moves"][:first])
        old = changes[first][0][0]
        new = changes[first][-1][1]
        d = rail.Defence(v)
        held = [n for n in (1, 2, 3) if d.check([old], n, True)]
        text = f"第 {first + 1} 手，{cell(old[0])} → {cell(old[1])} 只保证守 {max(held, default=0)} 轮。持续防守改走 {cell(new[0])} → {cell(new[1])}。"
    else:
        text = "延长观察后，后续走法相同。"
    print(g, i, note, text, [(len(x["moves"]), x["score"]) for x in lines], flush=True)
    title = f"{g} · 第 {i} 局 · 第 {start + 1} 手"
    pack = {
        "own": own[30:],
        "at": start,
        "games": lines,
        "examples": rail_study.exercises(offers[start]),
    }
    return (((g, i) != ("134", 54), g, i), (i, 0, title, note, text), pack)


def run(runs, source, output, workers):
    pe.arena.search.setup()
    jobs = list(rail_report.games(runs, source))
    with ProcessPoolExecutor(workers, initializer=pe.arena.search.setup) as pool:
        out = list(pool.map(item, jobs))
    items = list(filter(None, out))
    base = [j[0][-1]["score"] for j in jobs]
    for n in (2, 3):
        scores = [
            v[2]["games"][n]["score"] if v else b
            for b, v in zip(base, out, strict=True)
        ]
        print(
            n,
            [scores.count(x) for x in (1, 0.5, 0)],
            pe.arena.replan_eval.summary(scores, base, 4),
        )

    if not items:
        print("no filtered intervention")
        return
    html = panel.page(
        items,
        title="封住铁路后，何时能撤？",
        number=134,
        labels=("原版", "主版封路", "过滤低权重", "持续防守"),
        footer="只展示过滤后仍然回防的机器对照局。过滤版要求至少一格工兵权重达到 1/12。持续防守在过滤版基础上，接下来四次决策继续寻找能守三轮的走法。自救练习使用分叉处的假想工兵。",
    )
    with output.open("x") as f:
        f.write(html)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    pe.ev.inputs(p)
    for name in ("source", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--workers", type=int, default=2)
    run(**vars(p.parse_args()))
