"""Interactive offline challenge. Only public events leave the simulated games."""

import argparse
import json
from pathlib import Path

from junqi._engine import Game

from junqi.challenge119 import reverse
from junqi.envs.game import private_setup, reconstruct
from junqi.search import route_attack as route
from junqi.search.sampling import opening
from scripts import route_cases, route_check, route_report, route_variants
from scripts.assault_study import render
from scripts.continuation_study import NAMES, cell

arena = route_report.arena


def practice(proof, first, history, seed=13199):
    """One synthetic army. Enumerate legal replies only after the proof is fixed."""
    v = proof.root
    board = next(route_variants.draws(v, 1, seed))
    if history != route_variants.public(v):
        raise ValueError("practice prefix changed")

    def visit(prefix):
        game = Game(board, first)
        for event in history + prefix:
            if game.step(tuple(event[1:3])) != event:
                raise ValueError("impossible public prefix")
        if not game.is_terminal():
            m = proof.move(reconstruct(opening(v), 0, first, history + prefix))
            prefix = prefix + [game.step(m)]
        if game.is_terminal():
            if game.get_rewards()[0] != 1 or len(prefix) > 2 * proof.depth - 1:
                raise ValueError("unconverted practice line")
            rotated = Game([-x for x in board[::-1]], first ^ 1)
            for e in history + prefix:
                rev = reverse(e)
                if tuple(rotated.step(rev[1:3])) != rev:
                    raise ValueError("rotation mismatch")
            if not rotated.is_terminal() or rotated.get_rewards()[1] != 1:
                raise ValueError("rotation changed result")
            yield prefix
            return
        for reply in game.get_legal_actions():
            child = Game(board, first)
            for e in history + prefix:
                child.step(tuple(e[1:3]))
            yield from visit(prefix + [child.step(reply)])

    return sorted(visit([]), key=lambda p: (-len(p), p))


def item(g, i, version, board, first, t, base, after, source):
    h = base[:t]
    own = private_setup(board, 0)
    if after[:t] != h or arena.result(board, first, after) != 1:
        raise ValueError("misaligned pair")
    score = arena.result(board, first, base)
    v = reconstruct(own, 0, first, h)
    old = tuple(base[t][1:3])
    proof = route.start(v, old)
    if proof is None:
        raise ValueError("proof no longer available")
    audit = route_check.verify(proof)
    route_report.verify_path(own, first, after, proof)
    samples = practice(proof, first, h)
    pack = {
        "at": t,
        "own": own[30:],
        "games": [{"moves": base, "score": score}, {"moves": after, "score": 1}],
        "paths": samples,
    }
    a, b = proof.move(v)
    unit = "对" if g == "122" else "局"
    title = f"{source} {g} · 第 {i} {unit} · 第 {t + 1} 手"
    note = f"{version} 原着{NAMES[v.board[old[0]]]} {cell(old[0])} → {cell(old[1])}。"
    if old == (a, b):
        note += "新方案保留第一手，并预先核对后续应手。"
    else:
        note += f"新方案改走{NAMES[v.board[a]]} {cell(a)} → {cell(b)}。"
    if source.startswith("变阵"):
        note += "这是同一战史下的模拟续弈。"
    if (g, i) == ("129", 60):
        note += (
            "B2 可能是军长。师长硬攻有风险，司令进营后再攻，能吃掉 B2 所有可能的守子。"
        )
    elif (g, i) == ("129", 89):
        note += "军长绕路时，后方工兵已有机会。先走到 I5，就能沿铁路转弯威胁 B2。"
    elif (g, i) == ("130", 99):
        note += "留下军长挡在 B3。B1 的敌子若能绕路到 B4，就只能是工兵，吃不掉师长。"
    elif (g, i) == ("122", 1425):
        note += "团长回防要先碰 K3 的暗子。工兵从 I2 出营到 I1，能沿铁路转向 B2，抢先威胁 A2 的军旗。"
    summary = f"整棵搜索树已核对 {audit['replies']} 次对方应手。算上当前一步，我方最多走 {proof.depth} 步就能赢。"
    return (
        (score, -(len(base) - len(after)), -proof.depth, g, i),
        (i, 0, title, note, summary),
        pack,
    )


def matches(groups, results):
    for (g, i, version, r), d in route_report.paired(groups, results):
        if (g, i) != (d["group"], d["game"]):
            raise ValueError("wrong match")
        info = d["tests"].get("route", {})
        if "at" not in info and (g, i) not in {("130", 3), ("130", 100)}:
            continue
        yield item(
            g,
            i,
            version,
            r["board"],
            r["first"],
            info["start"],
            r["events"],
            route_report.line(r, info),
            "整局",
        )


def handoffs(source, index, results):
    with results.open() as f:
        records = list(map(json.loads, f))
    groups = route_cases.cases(source, 4500122, 4096, index)
    shown = set()
    for (entry, (b, first, h)), record in zip(groups, records, strict=True):
        if not all(record[k] == v for k, v in entry.items()):
            raise ValueError("handoff mismatch")
        res = record["results"]
        a, z = res["base"], res["route"]
        depth = z["depth"]
        if z["start"] != len(h) or (depth in shown and a["suffix"] == z["suffix"]):
            continue
        shown.add(depth)
        yield item(
            "122",
            entry["index"] + 1,
            "119",
            b,
            first,
            len(h),
            h + a["suffix"],
            h + z["suffix"],
            "接手",
        )
        # Reproduce the first alternate army at this handoff. Both controls
        # capture at K3, but neither gets home in time to stop the counterattack.
        if entry["index"] + 1 == 1425:
            v = reconstruct(private_setup(b, 0), 0, first, h)
            old = tuple(a["suffix"][0][1:3])
            plan = route.start(v, old)
            other = next(route_variants.draws(v, 1, 13102 + 1425))
            trial = route_variants.handoff((1425, 1, first, other, old, plan))[
                "results"
            ]
            if (
                trial["base"]["score"] != 0
                or trial["loose"]["suffix"] != trial["base"]["suffix"]
            ):
                raise ValueError("expected both controls to lose the same way")
            yield item(
                "122",
                1425,
                "119",
                other,
                first,
                len(h),
                h + trial["base"]["suffix"],
                h + trial["route"]["suffix"],
                "变阵 1 ·",
            )


def variants(source, path):
    """Include every score swing, checked against a fresh replay in both seats."""
    with path.open() as f:
        records = list(map(json.loads, f))
    for job, rec in zip(route_variants.jobs(source, 24), records, strict=True):
        i, j, first, b, _, plan = job
        if (rec["game"], rec["draw"]) != (i, j):
            raise ValueError("variant order")
        if rec["base"][1] == rec["route"][1]:
            continue
        if json.loads(json.dumps(route_variants.play_army(job))) != rec:
            raise ValueError("variant changed")
        h = route_variants.public(plan.root)
        yield item(
            "129",
            i,
            "119",
            b,
            first,
            len(h),
            h + rec["base"][0],
            h + rec["route"][0],
            f"变阵 {j} ·",
        )


def page(items):
    _, notes, games = zip(*sorted(items, key=lambda t: t[0]), strict=True)
    notes = [(n, 0, *entry[2:]) for n, entry in enumerate(notes, 1)]
    html = render(
        games,
        studies=notes,
        title="这条胜路能拦住吗？",
        number=131,
        labels=("原版", "新方案", "试着拦截"),
        footer="离线机器复盘。原版和新方案使用相同棋阵。变阵用假想敌阵重下，接手局从公开前缀开始。拦截练习会在分叉处换成一套相容假想敌阵，列出该阵所有合法应手。走法沿用棋盘上的坐标。练习只显示公开结果。胜路在生成练习敌阵前已确定。",
    )
    style, controls, script = (
        Path(__file__).with_name("route_panel.html").read_text().split("<!-- split -->")
    )
    edits = [
        ("</style>", style + "</style>"),
        (
            '<div aria-live="polite" id="readout">',
            controls + '<div aria-live="polite" id="readout">',
        ),
        ("version = 2,", "version = 1,"),
        ("for (const pack of games) {", "function prepare(pack) {"),
        (
            "      study = e.target.selectedIndex;",
            "      study = e.target.selectedIndex;\n      init();",
        ),
        (
            '      $("board").innerHTML = svg;',
            '      $("practice").hidden = version !== 2;\n      $("board").innerHTML = svg;',
        ),
        (
            "      version = 2;\n      update(games[study].at);",
            "      version = 2;\n      update(games[study].at+1);",
        ),
        (
            "    draw();\n  </script>",
            script + "\n    init();\n    draw();\n  </script>",
        ),
    ]
    for src, dst in edits:
        if html.count(src) != 1:
            raise ValueError("board template changed")
        html = html.replace(src, dst)
    return html


def run(output, results, runs, extra, variations):
    arena.search.setup()
    items = list(matches(route_report.ev.datasets(runs), results))
    if extra:
        items.extend(handoffs(*extra))
    if variations:
        items.extend(variants(*variations))
    if not items:
        raise ValueError(
            "no examples in these batches, include --extra or --variations"
        )
    with output.open("x") as f:
        f.write(page(items))
    print(
        "examples",
        len(items),
        "practice lines",
        sum(len(p["paths"]) for _, _, p in items),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    route_report.inputs(p)
    p.add_argument(
        "--extra", nargs=3, type=Path, metavar=("SOURCE", "INDEX", "HANDOFFS")
    )
    p.add_argument("--variations", nargs=2, type=Path, metavar=("BASE129", "VARIANTS"))
    run(**vars(p.parse_args()))
