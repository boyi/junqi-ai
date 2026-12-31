"""Offline, own-side replays and a fixed last-defender puzzle."""

import argparse
import json
from pathlib import Path

from junqi._engine import reply_reserve

from junqi.envs.game import private_setup, reconstruct
from junqi.search.blockade import analyze
from scripts import exits_report as stats
from scripts.assault_study import render
from scripts.intercept_study import decision, square

NOTES = {
    (
        "138b",
        21,
    ): "第 81 手连长若从 D1 去 E2，对手有 7 种应法不能保证守到第三轮。沿铁路回 I1 全能守。还要看第 93、95、101 手。",
    (
        "140b",
        39,
    ): "第 161 手，连长从 G1 去 G5，防守缺口从 6 种降到 3 种，最终守和。续防等到第 163 手才改，最后一枚棋被吃。",
    (
        "140b",
        54,
    ): "第 198 手，补缺版把 C1 → D1 改成 C1 → G1，胜变和。续防和提前版都没有改这一步，第 268 手夺旗。",
    (
        "139b",
        36,
    ): "第 144 手在回防承诺内改道，D5 → F5 补齐了 5 个缺口。再看第 164 手后的连续调整。",
    (
        "139b",
        48,
    ): "补缺版第 182 手从 E4 去 F5，原本的回防已经结束。缺口从 4 个降到 1 个，后来却输掉了原本能和的棋。",
    (
        "136",
        178,
    ): "第 116 手，从 K3 去 K4 随后能沿铁路北上，连长在第 124 手夺旗。备选版在第 116 手回了 J4，最后和棋。",
    (
        "140",
        24,
    ): "补缺版第 224 手，最后一枚棋从 G1 去 B1 后被吃掉。看终局检查，当时的 13 种走法都没能躲开这个威胁。",
    (
        "139",
        39,
    ): "第 97 手改去 I1，仍有同样的 3 种应法无法保证守到第三轮。多留退路，反而提前两手丢旗。",
    (
        "138b",
        4,
    ): "第 118 手回到 D3，解决了眼前的危险。两版都拖得更久，最后一枚棋还是被吃了。",
}


def lesson():
    data = json.loads(
        (Path(__file__).resolve().parents[1] / "tests/intercept_21.json").read_text()
    )
    h = data["events"][:78] + [[0, 10, 15, 0, -1, -1], [1, 53, 58, 1, -1, -1]]
    v = reconstruct([0] * 30 + data["own"], 0, data["first"], h)
    d = stats.policy.Defence(v)
    options = {}
    for m in v.actions:
        rows = reply_reserve(v.board, d.masks, v.quiet, m)
        if not rows and stats.policy.holds(d, [m], 2):
            raise ValueError("incomplete table")
        options[m[1]] = (
            [len(rows), *stats.reserve.measure(d, m).cost()] if rows else None
        )
    return {"board": v.board, "options": options}


def describe(z):
    if "replaced" not in z:
        return decision(z)
    i, j = z["move"]
    t = z["at"]
    a, b = z["before"], z["after"]
    note = f"原定去 {square(z['replaced'][1])}。对手应手中，不能保证守到第三轮的有 {a[0]} → {b[0]} 种。能守到第三轮的防法少于两条的有 {a[1]} → {b[1]} 种。"
    return [t, f"第 {t + 1} 手 · {square(i)} → {square(j)}", note]


def finish(own, first, h, decisions):
    """Explain a defeat without consulting the opponent's real ranks."""
    for t in range(len(h) - 2, max(-1, len(h) - 9), -2):
        v = stats.report.observe(own, first, h[:t])
        move = tuple(h[t][1:3])
        if h[t][0] or move not in v.actions:
            raise ValueError("not the last defender")
        outcomes = {m: analyze(v, m) for m in v.actions}
        exposed = sum(x.always_exposed for x in outcomes.values())
        safe = sum(not x.can_lose for x in outcomes.values())
        n = len(outcomes)
        note = f"共 {n} 种走法。"
        if exposed == n:
            note += (
                "每种走法在所有相容敌阵下都给对方留下立即获胜的机会。可以往前找原因。"
            )
        else:
            note += f"其中 {exposed} 种在所有相容敌阵下都让对方有机会立即取胜，{safe} 种能保证守过对方下一手。"
            if outcomes[move].always_exposed:
                note += "实战走法在每套相容敌阵下都有致命应手。"
            elif outcomes[move].can_lose:
                note += "实战走法在部分相容敌阵下有致命应手。"
            else:
                note += "实战走法能守过下一手。"
        for d in decisions:
            if d[0] == t:
                d[2] += note
                break
        else:
            decisions.append([t, f"第 {t + 1} 手 · 终局检查", note])
        if exposed < n:
            break
    decisions.sort()


def pack(r, row):
    key = row["group"], row["game"]
    games = []
    if "renew" not in row or "early" not in row:
        raise ValueError("run exits_renew and then exits_renew --early first")
    for mode in ("escape", "strict", "flex", "renew", "early"):
        item = stats.earlier(r, row, mode)
        h = stats.report.line(r, item)
        nodes = item["actions"] if item else []
        decisions = [
            describe(a) for a in nodes if "replaced" in a or a["move"] != a["old"]
        ]
        score = item["score"] if item else r["score"]
        if score == 0:
            finish(private_setup(r["board"], 0), r["first"], h, decisions)
        games.append(
            {
                "moves": h,
                "score": score,
                "decisions": decisions,
            }
        )
    at = next(
        t
        for t, events in enumerate(zip(*(g["moves"] for g in games), strict=False))
        if len({tuple(x) for x in events}) > 1
    )
    if any(g["moves"][at][0] for g in games):
        raise ValueError("opponent changed first")
    title = f"{key[0]} · 局 {key[1]}　" + " / ".join(
        "负和胜"[int(g["score"] * 2)] for g in games
    )
    note = NOTES.get(
        key,
        f"第 {at + 1} 手。139、补缺、备选、续防、提前依次走到"
        + "、".join(square(g["moves"][at][2]) for g in games)
        + "。",
    )
    text = "补缺只在减少第三轮防守缺口时改走。备选也接受缺口相同但多了退路的走法。续防只在履行已有承诺且能补齐缺口时开始使用补缺。提前版允许在承诺期间先补一部分。"
    order = (list(NOTES).index(key) if key in NOTES else len(NOTES), key)
    return (
        order,
        {"own": private_setup(r["board"], 0)[30:], "at": at, "games": games},
        (key[0], 0, title, note, text),
    )


def run(output, sets):
    cases = []
    for g, source, results in sets:
        for r, row in stats.records([(g, source)], Path(results)):
            if row.get("flex"):
                cases.append(pack(r, row))
    _, packs, notes = zip(*sorted(cases, key=lambda x: x[0]), strict=True)
    page = render(
        packs,
        studies=notes,
        title="只剩一枚能动，往哪退？",
        number=140,
        labels=("139", "补缺", "备选"),
        footer="与带搜索的 061 对弈。只能看见己方视角。练习固定在 138b 第 21 局，与当前选择的对局无关。",
    )
    for g in {case[0] for case in notes}:
        page = page.replace(f"第 {g} 组 · {g} · 局 ", f"第 {g} 组 · 局 ")
    panel, js = (
        Path(__file__).with_name("exits_panel.html").read_text().split("<!--logic-->")
    )
    for old, new in [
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
        ("version = 2,", "version = 4,"),
        (
            'id="candidate">备选</button>',
            'id="candidate">备选</button><button id="renew">续防</button><button id="early">提前</button>',
        ),
        ('"camp", "candidate"]', '"camp", "candidate", "renew", "early"]'),
        ('"补缺", "备选"]', '"补缺", "备选", "续防", "提前"]'),
        (
            '$("prev").onclick',
            '$("early").onclick = () => {version = 4; update(games[study].at); };\n$("renew").onclick = () => {version = 3; update(games[study].at); };\n$("prev").onclick',
        ),
    ]:
        if page.count(old) != 1:
            raise ValueError("changed template")
        page = page.replace(old, new)
    output.write_text(page)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--set", dest="sets", action="append", nargs=3, required=True)
    run(**vars(p.parse_args()))
