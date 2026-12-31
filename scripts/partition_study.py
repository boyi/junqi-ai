"""Public events for four strategies and a playable conditional counterattack."""

import argparse
import json
from pathlib import Path

from junqi.envs.game import private_setup, reconstruct
from scripts import partition_report as report
from scripts.assault_study import render
from scripts.continuation_study import NAMES, cell

ck = report.ck
pe = report.pe


def exercises(c):
    v = c.root
    s = ck.position(v)
    out = []
    for d in c.risks:
        for r in d.ranks:
            fixed = ck.State(s.board, {**s.known, d.cell: frozenset({r})}, s.quiet)
            strategy = ck.refute(fixed, c.old)
            if not strategy:
                raise ValueError("conditional attack unavailable")
            b = ck.draw(v, d, r, 13200 + r)
            lines = ck.exercise(b, v, c.old, strategy, 0)
            if not lines or lines != ck.exercise(b, v, c.old, strategy, 1):
                raise ValueError("incomplete exercise")
            if len({l[:2] for l in lines}) != 1:
                raise ValueError("response from different observations")
            out.append({"label": f"{cell(d.cell)} 是{NAMES[r]}", "lines": lines})
    return out


def describe(c, stats):
    v = c.root

    def action(m):
        a, b = m
        return f"{NAMES[v.board[a]]} {cell(a)} → {cell(b)}"

    note = f"原着{action(c.old)}。备选为{action(c.move)}。"
    d = c.peak("belief")
    mass = 100 * len(d.ranks) / len(d.support)
    note += f"若 {cell(d.cell)} 是{'、'.join(NAMES[r] for r in d.ranks)}，对手有两轮内制胜的走法。"
    explain = f"这组军衔的网络权重为 {d.weight:.1%}，等权为 {mass:.1f}%。"
    if stats["window"] != stats["belief"]:
        explain += "延长防守改变了比分。"
    return note, explain


def item(job):
    (g, i, version, r), rec, w = job
    if any((d["group"], d["game"]) != (g, i) for d in (rec, w)):
        raise ValueError("wrong game")
    branches = rec["trials"]
    selected = {
        "base": None,
        "belief": branches.get("belief"),
        "equal": branches.get("equal"),
        "window": w if "at" in w else None,
    }
    ts = [d["at"] for d in selected.values() if d]
    if not ts:
        return
    t = min(ts)
    first = r["first"]
    h = r["events"][:t]
    own = private_setup(r["board"], 0)
    v = reconstruct(own, 0, first, h)
    c = pe.cover.propose(pe.controller(version).actor, v, tuple(r["events"][t][1:3]))
    lines = []
    scores = {}
    for mode, d in selected.items():
        events = report.path(r, d)
        if events[:t] != h or (d and d["at"] == t and tuple(events[t][1:3]) != c.move):
            raise ValueError("different prefix")
        score = report.score(r, events)
        if score != (d["score"] if d else r["score"]):
            raise ValueError("wrong terminal result")
        lines.append({"moves": events, "score": score})
        scores[mode] = score
    examples = exercises(c)
    note, summary = describe(c, scores)
    if selected["belief"]:
        pivot = selected["belief"]["at"]
        root = reconstruct(own, 0, first, r["events"][:pivot])
        if len({a for a, _ in root.actions}) == 1:
            summary += "网络版首次回防时仅一枚棋能走，单子保护版会沿用原版。"
    title = f"{g} · 第 {i} 局 · 第 {t + 1} 手"
    if (g, i) == ("127", 24):
        summary += "第 100 手让司令回到 C1，再回 K1，最终守和。"
    if (g, i) == ("129", 45):
        summary += "连长是唯一能走的棋子。干预后躲过眼前风险，后来兑子，最终无棋可走。"
    if (g, i) == ("132", 127):
        summary += "原版只剩工兵能动，走 G3 → B4，下一手夺旗。先退到 H4，后来再进 B4 时被兑掉。"
    if (g, i) == ("131", 45):
        summary += (
            "团长退到 D5 仅延后了败局。第 69 手起又出现了五次两轮内可能无棋可走的风险。"
        )
    priority = (
        {("127", 24): 0, ("132", 127): 1, ("129", 45): 2, ("131", 45): 3}.get(
            (g, i), 4
        ),
        -abs(max(scores.values()) - min(scores.values())),
        g,
        i,
    )
    return (
        priority,
        (i, 0, title, note, summary),
        {"own": own[30:], "at": t, "games": lines, "examples": examples},
    )


def page(
    items,
    *,
    title="这一步该回防吗？",
    number=132,
    labels=("原版", "网络估计", "军衔等权", "延长防守"),
    footer="机器对照。前四版共用同一棋阵。网络估计和军衔等权都用 25% 门槛。延长防守在网络版回防后继续检查三轮风险。权重不能当作实际败率。自救练习另用相容假想阵，对手按已验证的路线进攻，实战对手可能错过机会。",
):
    _, notes, games = zip(*sorted(items, key=lambda x: x[0]), strict=True)
    html = render(
        games,
        studies=[(n, *x[1:]) for n, x in enumerate(notes, 1)],
        title=title,
        number=number,
        labels=labels[:3],
        footer=footer,
    )
    style, panel, script = (
        Path(__file__)
        .with_name("partition_panel.html")
        .read_text()
        .split("<!-- split -->")
    )
    changes = [
        ("</style>", style + "</style>"),
        (
            f'<button id="candidate">{labels[2]}</button>',
            f'<button id="candidate">{labels[2]}</button><button id="sustain">{labels[3]}</button>',
        ),
        (
            '<div aria-live="polite" id="readout">',
            panel + '<div aria-live="polite" id="readout">',
        ),
        ("for (const pack of games) {", "function prepare(pack) {"),
        (
            '["original", "camp", "candidate"]',
            '["original", "camp", "candidate", "sustain"]',
        ),
        (
            json.dumps(labels[:3], ensure_ascii=False),
            json.dumps(labels, ensure_ascii=False),
        ),
        (
            '      $("board").innerHTML = svg;',
            """      $("challenge").hidden = version !== 4;
      $("try").setAttribute("aria-pressed",version===4);
      $("try").textContent=version===4?"回到原版":"试着自救";
      $("board").innerHTML = svg;""",
        ),
        (
            "study = e.target.selectedIndex;",
            "study = e.target.selectedIndex;\n      init();",
        ),
        ("    draw();\n  </script>", script + "\n    draw();\n  </script>"),
    ]
    for old, new in changes:
        if html.count(old) != 1:
            raise ValueError(f"replay template mismatch {old}")
        html = html.replace(old, new)
    return html


def run(runs, primary, extended, output):
    pe.arena.search.setup()
    items = list(filter(None, map(item, report.games(runs, primary, extended))))
    if not items:
        raise ValueError("no changed games in the chosen batches")
    with output.open("x") as f:
        f.write(page(items))
    print(
        len(items),
        "games",
        sum(len(e["lines"]) for _, _, x in items for e in x["examples"]),
        "lines",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    pe.ev.inputs(p)
    for name in ("primary", "extended", "output"):
        p.add_argument(name, type=Path)
    run(**vars(p.parse_args()))
