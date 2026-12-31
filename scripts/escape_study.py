"""Offline masked board with three complete lines per changed game."""

import argparse
import json
from pathlib import Path

import torch
from junqi._engine import public_coverage

from junqi.envs.game import private_setup
from scripts import escape_report as audit
from scripts.assault_study import render

NOTES = {
    ("138", 17): "营长避开边路。两种尝试都等到连续 70 手未交战，判和。",
    ("138", 19): "看第 157 和 161 手。司令两次改变原定去 C3 的计划，最终守和。",
    ("138", 33): "第 71 手先进 I3 行营。还要在第 81 手换走 F5，才能在这条线上守和。",
    (
        "138",
        77,
    ): "对方军旗已亮。原策略第 115 手夺旗。只比覆盖时，第 109 手旅长折返 K5，反而先丢旗。",
    ("138", 98): "连长多次返回 D3，最终沿 C3、B3、B2 夺旗。原策略到第 151 手和棋。",
    (
        "136",
        42,
    ): "只改前两次仍能和。第 144 手师长改去 G5，第 146 手放弃回到 K5，三手后被夺旗。",
    ("136", 164): "工兵不走 G4，先到 I3。第 118 手改去 D5，最终从 A5 转入 A4 夺旗。",
    ("137", 7): "多留退路仍然输掉残局。把进度条拖回第 73、77 手，看更早的两次回防。",
    (
        "137",
        94,
    ): "第 120 手师长放弃横走 G2，沿边路去了 I5。两条新路线都拖到第 182 手判和。",
}


def scenario():
    board = [0] * 60
    board[58], board[53], board[47] = 12, 11, 8
    cells = (34, 41, 17, 50, 29)
    for i in (1, *cells):
        board[i] = -13
    rows = []
    for ranks in ((10, 5, 1, 8, 4), (1, 4, 8, 5, 10), (5, 10, 4, 1, 8)):
        r = [0] * 60
        r[1] = 1 << 12
        for i, k in zip(cells, ranks, strict=True):
            r[i] = 1 << k
        rows.append(r)
    return board, rows, (47, 48)


def lesson():
    b, rows, act = scenario()
    opts = []
    for row in rows:
        first, upper, best, branches = public_coverage(b, [row], 0, [act])[0]
        if first != 1 or upper != 1 or best != 1:
            raise ValueError("unexpected synthetic loss")
        (reply,) = (
            [j for i, j in safe] for _, e, safe in branches if e[1:3] == [41, 42]
        )
        opts.append(reply)
    for src, dst in (act, (41, 42)):
        b[dst], b[src] = b[src], 0
    return {"board": b, "answers": opts}


def square(i):
    return "ABCDEFGHIJKL"[i // 5] + str(i % 5 + 1)


def decision(p):
    before, after = p["before"], p["after"]
    src, j = p["move"]
    old = p["old"][1]
    desc = (
        f"覆盖 {before[2]} → {after[2]} / 16"
        if p["cause"] == "coverage"
        else f"退路 {before[3]} → {after[3]}"
    )
    return [
        p["at"],
        f"第 {p['at'] + 1} 手 · {square(src)} 去 {square(j)}",
        f"原定去 {square(old)}。{desc}。",
    ]


def pack(g, i, r, h, y, rows, modes):
    at = min(q["plans"][0]["at"] for q in rows if q["plans"])
    b = r["board"]
    games = []
    for row in [None, *reversed(rows)]:
        line = audit.replay(h, row) if row else h
        score = row["score"] if row else y
        if (
            h[:at] != line[:at]
            or audit.trial.arena.result(b, r["first"], line) != score
        ):
            raise ValueError("bad study")
        games.append(
            {
                "moves": line,
                "score": score,
                "decisions": [decision(p) for p in row["plans"]] if row else [],
            }
        )
    value = {"at": at, "own": private_setup(b, 0)[30:], "games": games}
    labels = "负和胜"
    verdict = " / ".join(labels[int(q["score"] * 2)] for q in games)
    caption = f"{g} · 局 {i}　{verdict}"
    note = f"第 {at + 1} 手从 {square(h[at][1])} 出发，原策略走到 {square(h[at][2])}。"
    if rows[0].get("veto"):
        note += {
            ("136", 42): "对比第 144 手。放弃去 G5，就不必在第 146 手被迫远离军旗。",
            ("138", 77): "第 101 手保留 K2，放弃去 J4。旅长后来仍有机会夺旗。",
        }.get((g, i), "")
    else:
        note += NOTES.get((g, i), "")
    end = "　".join(
        f"{name} {len(q['decisions'])} 次"
        for name, q in zip(modes, games[1:], strict=True)
    )
    if rows[0].get("veto"):
        for t, (a, b) in enumerate(
            zip(games[1]["moves"], games[2]["moves"], strict=False)
        ):
            if a != b:
                games[2]["decisions"].append(
                    [
                        t,
                        f"第 {t + 1} 手 · 保留 {square(b[2])}",
                        f"放弃去 {square(a[2])} 的计划。它有一条分支会迫使我方走入必败局面。",
                    ]
                )
                games[2]["decisions"].sort()
                break
    changed = any(q["score"] != y for q in games)
    return (not changed, g != "138", i), value, (g, 0, caption, note, end)


@torch.no_grad()
def run(output, sets, veto):
    audit.trial.arena.search.setup()
    modes = ("兼顾退路", "排除必败") if veto else ("只比覆盖", "兼顾退路")
    cases = []
    for g, source, wide, narrow, tree, weights in sets:
        if not g.isdecimal() and g != "138b":
            raise ValueError("invalid batch")
        for (_, i, _, r), h, y, rows in audit.records(
            [(g, Path(source))],
            None if tree == "-" else Path(tree),
            None if weights == "-" else Path(weights),
            [Path(wide), Path(narrow)],
        ):
            if bool(rows[0].get("veto")) != veto or rows[1].get("veto"):
                raise ValueError("unexpected policy")
            if any(q["plans"] for q in rows):
                cases.append(pack(g, i, r, h, y, rows, modes))
    cases.sort(key=lambda c: c[0])
    _, packs, notes = zip(*cases, strict=True)
    page = render(
        packs,
        studies=notes,
        title="最后一枚棋往哪走？",
        number=138,
        labels=("原策略", *modes),
        footer="与带搜索的 061 进行的机器对局。137 批次以 137 为原策略，其他批次以 119 为原策略。覆盖数指 16 次抽样中，能用同一套公开应手守过对手两次行动的样本数。退路数指最难应对的公开分支中还有几种安全走法。",
    )
    panel, js = (
        Path(__file__).with_name("escape_panel.html").read_text().split("<!--logic-->")
    )
    for key, new in [
        ("<article>", panel + "<article>"),
        (
            "fork = at === pack.at,",
            "fork = at === pack.at || g.decisions.some(d => d[0] === at),",
        ),
        (
            '$("board").innerHTML = svg;',
            'updateChoices(g); $("board").innerHTML = svg;',
        ),
        (
            "let timer = null;",
            js.replace("LESSON_DATA", json.dumps(lesson())) + "\nlet timer = null;",
        ),
        ("分叉前的箭头", "分叉或改走前的箭头"),
    ]:
        if page.count(key) != 1:
            raise ValueError("unexpected board template")
        page = page.replace(key, new)
    for g, _, caption, *_ in notes:
        page = page.replace(f"第 {g} 组 · {caption}", caption)
    with output.open("x") as f:
        f.write(page)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--veto", action="store_true")
    p.add_argument(
        "--set",
        dest="sets",
        nargs=6,
        action="append",
        required=True,
        metavar=("BATCH", "OPENING", "WIDE", "NARROW", "TREE", "WEIGHTS"),
    )
    run(**vars(p.parse_args()))
