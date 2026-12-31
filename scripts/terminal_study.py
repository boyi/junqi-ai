"""Offline board: matched tournament branches and their imagined public continuations."""

import argparse
import json
from pathlib import Path

import torch

from scripts import terminal_eval as ev
from scripts.assault_study import render
from scripts.continuation_study import NAMES, cell
from scripts.terminal_finish import conversions

ROOT = Path(__file__).resolve().parent


def full_search(groups, rows, source):
    """Check the hypothetical arms on the regenerated boards, without saving ranks."""
    if source is None:
        return {}
    work = {case.key: (case, o) for case, o in ev.cases(groups)}
    idx = {}
    with source.open() as f:
        for d in map(json.loads, f):
            key = d["group"], d["game"]
            k = d["army"]
            pool = idx.setdefault(key, {})
            if key not in work or type(k) is not int or k in pool:
                raise ValueError("unknown or duplicated probe")
            pool[k] = d
    for key, records in idx.items():
        case, o = work[key]
        view = ev.reconstruct(case.own, 0, case.first, case.history)
        base, _ = ev.arena.controller(case.version)
        if case.version != "119":
            base = base.base
        boards = [
            b
            for seed in ev.policy.SEEDS
            for b in ev.arena.plan.armies(base, view, seed=seed)
        ]
        if set(records) != set(range(len(boards))):
            raise ValueError("incomplete full search")
        for k, b in enumerate(boards):
            rec = records[k]
            if len(rec["paths"]) != 2 or len(rec["scores"]) != 2:
                raise ValueError("need both arms")
            for j, (line, score) in enumerate(
                zip(rec["paths"], rec["scores"], strict=True)
            ):
                ref = rows[key][1]["paths"][k][2 + j]
                if (
                    not line
                    or line[:3] != ref[:3]
                    or tuple(line[0][1:3]) != (o.new if j else o.old)
                ):
                    raise ValueError("incompatible searched reply")
                if ev.arena.result(b, case.first, case.history + line) != score:
                    raise ValueError("invalid full game reward")
    return idx


def entries(groups, rows, probes):
    for case, o in ev.cases(groups):
        g, i = case.key
        ballot, d = rows[case.key]
        version, data, branches = groups[g]
        old = data[i - 1]
        new = branches[i]["early"]
        t = o.ply - 1
        v = ev.reconstruct(case.own, 0, case.first, case.history)
        a, b = o.old
        x, y = o.new
        tag = {"extra": "123 补充", "130": "130 新阵"}.get(g, g + " 旧阵")
        title = f"{tag} · 第 {i} 局 · 第 {t + 1} 手"
        text = f"原着{NAMES[v.board[a]]} {cell(a)} → {cell(b)}。换着{NAMES[v.board[x]]} {cell(x)} → {cell(y)}。"
        full = probes.get(case.key, {})
        samples = []
        for k, (scores, paths) in enumerate(zip(ballot.rows, d["paths"], strict=True)):
            extra = full.get(k, {"scores": [], "paths": []})
            samples.append(
                {"scores": [*scores, *extra["scores"]], "paths": paths + extra["paths"]}
            )
        if ballot.rows:
            f, r, u, w = ballot.margins()
            note = f"换着的总分差　快速 {f:+g}，先搜索 {r:+g}。两种推演相加，第一批 {u:+g}，第二批 {w:+g}。"
        else:
            note = "没有得到完整的相容样本，保留原着。"
        pack = {
            "at": t,
            "own": case.own[30:],
            "samples": samples,
            "actual": [{"moves": p["events"], "score": p["score"]} for p in (old, new)],
            "pick": int(ballot.accept()),
            "model": version,
            "full": bool(full),
        }
        order = (
            not full,
            not (g == "130" and ballot.accept()),
            old["score"] == new["score"],
            g != "130",
            g,
            i,
        )
        yield order, (old["n"] + 1, 0, title, text, note), pack


def flag_entries(groups):
    for g, i, old, own, (t, (a, b), (x, y), attack), line in conversions(groups):
        v = ev.reconstruct(own, 0, old["first"], old["events"][:t])
        title = f"夺旗 · {g} 第 {i} 局 · 第 {t + 1} 手"
        text = f"原着{NAMES[v.board[a]]} {cell(a)} → {cell(b)}。换着{NAMES[v.board[x]]} {cell(x)} → {cell(y)}。"
        note = f"军旗已确定在 {cell(attack[1])}。换着能保证下一手夺旗，或更早取胜。此项独立检查，不使用终局投票。"
        pack = {
            "at": t,
            "own": own[30:],
            "samples": [],
            "actual": [
                {"moves": old["events"], "score": old["score"]},
                {"moves": line, "score": 1},
            ],
            "pick": 1,
            "model": groups[g][0],
            "full": False,
            "proof": True,
        }
        yield (-1, g != "130", g, i), (old["n"] + 1, 0, title, text, note), pack


def page(items):
    if not items:
        raise ValueError("no matched decisions")
    _, notes, packs = zip(*sorted(items, key=lambda t: t[0]), strict=True)
    page = render(
        packs,
        studies=notes,
        title="换一步，能多得分吗？",
        number=130,
        labels=("原着", "换着", "此前四手"),
        footer="机器对局。对照局使用原来的布阵。其他路线从分叉处换成与此前战史相容的假想敌阵。快速用 061 网络续弈。先搜索让对方应手、我方回应，走完新计划再转快速。全程搜索仅用于事后核对。两种推演与两批暗阵都支持换着时才采纳。",
    )
    html = (ROOT / "terminal_panel.html").read_text()
    style, controls, script = html.split("<!-- split -->")
    changes = [
        ("</style>", style + "</style>"),
        ('<div class="row" id="versions"', controls + '<div class="row" id="versions"'),
        ("version = 2,", "version = 0,"),
        ("for (const pack of games) {", "function prepare(pack) {"),
        ('["original", "camp", "candidate"]', '["original", "camp"]'),
        (
            '    $("example").onchange = (e) => {\n      study = e.target.selectedIndex;\n      update(games[study].at);\n    };',
            script,
        ),
        (
            "      version = 2;\n      update(games[study].at);",
            "      update(games[study].at - 4);",
        ),
        ("    draw();\n  </script>", "    selectGame(0);\n  </script>"),
    ]
    for before, after in changes:
        if page.count(before) != 1:
            raise ValueError("changed offline template")
        page = page.replace(before, after)
    return page


@torch.no_grad()
def run(output, samples, runs, full, flags=False):
    ev.arena.search.setup()
    groups = ev.datasets(runs)
    rows = ev.load(groups, samples)
    probes = full_search(groups, rows, full)
    items = list(entries(groups, rows, probes))
    if flags:
        items.extend(flag_entries(groups))
    html = page(items)
    with output.open("x") as f:
        f.write(html)
    print(
        "decisions",
        len(items),
        "trajectories",
        sum(2 + sum(len(w["paths"]) for w in p["samples"]) for _, _, p in items),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("samples", type=Path)
    p.add_argument("--full", type=Path)
    p.add_argument(
        "--flags", action="store_true", help="include separate known-flag conversions"
    )
    ev.inputs(p)
    run(**vars(p.parse_args()))
