"""Offline masked replays, with an independent defence exercise at move 101."""

import argparse
import json
from pathlib import Path

from junqi.envs.game import private_setup, reconstruct
from scripts import intercept_report as report
from scripts.assault_study import render

NOTES = {
    (
        "137",
        99,
    ): "第 89 手，旅长去 B5 会被已确认的司令吃掉。改走 C5 依然能守三轮，最后和棋。",
    (
        "138",
        71,
    ): "从第 111 手看。营长去 K5 会被吃掉，但能守和。禁送版改去 C4，后来丢旗。",
    (
        "138b",
        21,
    ): "原策略第 99 手离开 D2，四条工兵路线都挡不住。提前回防后，对手延迟进攻，仍然得手。展开上方练习再试一次。",
    (
        "136",
        72,
    ): "第 114 手回到 G1，两手后又去 G4。择优版丢了和棋。切换退路版看第 142 手，回 C2 后守和。",
    (
        "139b",
        48,
    ): "第 172 手，回防版走 L5 → K5，下一手被吃。禁送版留在原地。两版都和棋，终局相差 86 手。",
    ("137", 37): "第 63 手司令沿边路去 K5，后来回到上半场，第 145 手夺旗。",
    ("138b", 40): "第 112 手军长从 B1 退到 J1，撑到第 193 手和棋。",
    ("139", 39): "第 96 手对手按预想从 A5 走到 B5。两轮内守住了，最终仍然丢旗。",
}


def lesson():
    data = json.loads(
        (Path(__file__).resolve().parents[1] / "tests/intercept_21.json").read_text()
    )
    v = reconstruct(
        [0] * 30 + data["own"],
        0,
        data["first"],
        data["events"] + [[0, 16, 15, 0, -1, -1], [1, 13, 19, 0, -1, -1]],
    )
    policy = report.policy
    safe = policy.holds(policy.Defence(v), v.actions, 2)
    s = report.audit.ck.position(v)
    for m in v.actions:
        _, q = next(report.audit.ck.advance(s, m))
        blocked = (19, 51) not in dict(report.audit.ck.replies(q))
        if (m in safe) != blocked or m[0] != 15:
            raise ValueError("unexpected geometry")
        if report.audit.covers(s, m, 2) != (m in safe):
            raise ValueError("different reply tree")
    return {
        "board": v.board,
        "options": [j for _, j in v.actions],
        "safe": sorted(j for _, j in safe),
    }


def square(i):
    return "ABCDEFGHIJKL"[i // 5] + str(i % 5 + 1)


def decision(a):
    t = a["at"]
    i, j = a["move"]
    before = square(a["old"][1])
    note = f"原定去 {before}。"
    if "raids" in a:
        marks = "、".join(square(k) for k in sorted({k for k, _ in a["raids"]}))
        note += f"警戒 {marks} 的潜在工兵。"
        note += (
            "全线能守三轮。"
            if a["full"]
            else "能守两轮，若对手走出预警路线，再守一轮。"
        )
    elif a.get("escape"):
        note += "这是允许的空格走法中，唯一可以保证对手下一手无法取胜的落点。"
    else:
        note += f"兑现之前的防守，还需守过对手 {a['depth']} 手。"
    return [t, f"第 {t + 1} 手 · {square(i)} → {square(j)}", note]


def pack(r, row):
    key = row["group"], row["game"]
    h = r["events"]
    at = row["stage"]["actions"][0]["at"]
    games = []
    for mode in (None, "stage", "guarded", "prefer", "escape"):
        item = row.get(mode)
        line = report.line(r, item)
        if h[:at] != line[:at]:
            raise ValueError("inconsistent opening")
        nodes = item["actions"] if item else []
        decisions = [decision(a) for a in nodes if a["old"] != a["move"]]
        if key == ("138b", 21) and mode is None:
            decisions.append(
                [98, "第 99 手 · D2 → C2", "假设 C4 是工兵，走 D5 后就能转到 K2 排雷。"]
            )
        if mode == "guarded":
            for t, (x, y) in enumerate(zip(games[1]["moves"], line, strict=False)):
                if x == y:
                    continue
                if not y[0] and not any(d[0] == t for d in decisions):
                    decisions.append(
                        [
                            t,
                            f"第 {t + 1} 手 · 保留 {square(y[2])}",
                            f"排除去 {square(x[2])} 的回防方案。对手能白吃这枚棋子。",
                        ]
                    )
                    decisions.sort()
                break
        score = item["score"] if item else r["score"]
        games.append({"moves": line, "score": score, "decisions": decisions})
    title = f"{key[0]} · 局 {key[1]}　" + " / ".join(
        "负和胜"[int(x["score"] * 2)] for x in games
    )
    note = NOTES.get(
        key,
        f"第 {at + 1} 手，原定 {square(h[at][1])} 去 {square(h[at][2])}。对照回防后的路线。",
    )
    text = "回防优先保旗。禁送排除一定能被白吃的落点。择优在防守保证相同时优先保子。退路版还会保留最后一枚棋的安全落点。"
    value = {"at": at, "own": private_setup(r["board"], 0)[30:], "games": games}
    return (
        (list(NOTES).index(key) if key in NOTES else len(NOTES), key),
        value,
        (key[0], 0, title, note, text),
    )


def run(output, sets):
    cases = []
    for g, source, results in sets:
        if not (g.isdecimal() or g in ("138b", "139b")):
            raise ValueError("invalid batch")
        for r, row in report.records([(g, source)], Path(results)):
            if row.get("stage", {}).get("actions"):
                cases.append(pack(r, row))
    _, packs, notes = zip(*sorted(cases, key=lambda c: c[0]), strict=True)
    page = render(
        packs,
        studies=notes,
        title="工兵上铁路之前",
        number=139,
        labels=("119", "回防", "禁送"),
        footer="与带搜索的 061 对弈。只显示己方视角。练习取自固定局面，与当前选择的对局无关。",
    )
    panel, js = (
        Path(__file__)
        .with_name("intercept_panel.html")
        .read_text()
        .split("<!--logic-->")
    )
    for old, new in [
        ("<article>", panel + "<article>"),
        (
            "fork = at === pack.at,",
            "fork = at === pack.at || g.decisions.some(d=>d[0]===at),",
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
        (
            'id="candidate">禁送</button>',
            'id="candidate">禁送</button><button id="prefer">择优</button><button id="escape">退路</button>',
        ),
        ('"camp", "candidate"]', '"camp", "candidate", "prefer", "escape"]'),
        ('"回防", "禁送"]', '"回防", "禁送", "择优", "退路"]'),
        ("version = 2,", "version = 4,"),
        (
            '$("prev").onclick',
            '$("escape").onclick = () => { version=4; update(games[study].at); }; $("prefer").onclick = () => { version=3; update(games[study].at); };\n$("prev").onclick',
        ),
    ]:
        if page.count(old) != 1:
            raise ValueError(f"unexpected template: {old}")
        page = page.replace(old, new)
    for g, _, caption, *_ in notes:
        page = page.replace(f"第 {g} 组 · {caption}", caption)
    with output.open("x") as f:
        f.write(page)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--set", dest="sets", action="append", nargs=3, required=True)
    run(**vars(p.parse_args()))
