"""Interactive offline challenge. Only public events leave the simulated games."""

import argparse
import json
from pathlib import Path
from random import Random

from junqi._engine import Game

from junqi.challenge119 import reverse
from junqi.envs.game import private_setup, reconstruct
from junqi.search import route_attack as route
from junqi.search.evidence import Evidence
from junqi.search.sampling import Sampler, opening
from junqi.search.tree import Simulation
from scripts import route_cases, route_check, route_report
from scripts.assault_study import render
from scripts.continuation_study import NAMES, cell

arena = route_report.arena


def practice(proof, first, history, seed=13199):
    """One synthetic army. Enumerate legal replies only after the proof is fixed."""
    v = proof.root
    board = opening(v)
    e = Evidence(v.history, stable_sampling=True)
    for t, r in Sampler(e, [[1] * 12] * 25).draw(Random(seed)).items():
        board[t] = -r
    if Simulation(board, v.history).decision() != v:
        raise ValueError("practice army changed public evidence")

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
    title = f"{source} {g} · 第 {i} 局 · 第 {t + 1} 手"
    note = f"{version} 原着{NAMES[v.board[old[0]]]} {cell(old[0])} → {cell(old[1])}。"
    if old == (a, b):
        note += "新方案保留第一手，并预先核对后续应手。"
    else:
        note += f"新方案改走{NAMES[v.board[a]]} {cell(a)} → {cell(b)}。"
    summary = f"已核对 {audit['replies']} 个对手应手机会。最多再走 {proof.depth} 次我方棋即可取胜，包含当前一步。"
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
        if z["start"] != len(h) or (depth in shown and a["score"] == 1):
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


def page(items):
    _, notes, games = zip(*sorted(items, key=lambda t: t[0]), strict=True)
    html = render(
        games,
        studies=notes,
        title="这条胜路能拦住吗？",
        number=131,
        labels=("原版", "新方案", "试着拦截"),
        footer="离线机器复盘。前两条路线用同一原阵，接手局从公开前缀开始。拦截练习会在分叉处换成一套相容假想敌阵，列出该阵所有合法应手。走法沿用棋盘上的坐标。练习只显示公开结果。胜路在生成练习敌阵前已确定。",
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


def run(output, results, runs, extra):
    arena.search.setup()
    items = list(matches(route_report.ev.datasets(runs), results))
    if extra:
        items.extend(handoffs(*extra))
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
    run(**vars(p.parse_args()))
