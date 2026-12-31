"""Six paired lines and conditional engineer drills, with the opposing army hidden."""

import argparse
import json
from pathlib import Path

from junqi._engine import Game

from junqi.challenge119 import reverse
from junqi.envs.game import private_setup, rotate
from junqi.search.evidence import Evidence, combat
from junqi.search.sampling import match, opening
from junqi.search.tree import Simulation
from scripts import partition_study as study
from scripts import timing_late as late
from scripts import timing_pressure
from scripts.continuation_study import NAMES, cell

report = late.report
data = report.data
LABELS = ("原版", "立即回防", "等待一次", "两次回防", "两步模型", "保留机会")
KEYS = ("00", "10", "01", "11")
RESULT = ("移步", "吃子", "阵亡", "同归于尽")


def hypothetical(v, m, k, result):
    e = Evidence(v.history)
    opts = e.options.copy()
    opts[e.at[k]] = {1}
    a, b = m
    if v.board[b]:
        token = e.at[b]
        opts[token] = {r for r in opts[token] if combat(v.board[a], r) == result}
    choices = {i: sorted(rs) for i, rs in opts.items()}
    army = match(choices, sorted(opts, key=lambda i: len(opts[i])))
    initial = opening(v)
    for i, r in army.items():
        initial[i] = -r
    if Simulation(initial, v.history).decision() != v:
        raise ValueError("changed exercise observation")
    return initial


def replies(v, m, k, z, seat):
    b = hypothetical(v, m, k, z)
    flag = v.board.index(12)
    gate = flag - 5
    initial = [-r for r in b[::-1]] if seat else b

    def move(game, action):
        x = game.step(rotate(action, seat))
        return reverse(x) if seat else tuple(x)

    def setup():
        game = Game(initial, v.history[0][0] ^ seat)
        for e in v.history:
            if move(game, e[1:3]) != (*e[:4], *e[5:]):
                raise ValueError("different battle history")
        x = move(game, m)
        if x[3] != z:
            raise ValueError("different combat")
        y = move(game, (k, gate))
        return game, x, y

    game, _, _ = setup()
    lines = []
    for raw in game.get_legal_actions():
        g, x, y = setup()
        answer = move(g, rotate(raw, seat))
        win = move(g, (gate, flag))
        if win[3] != 4 or not g.is_terminal() or g.get_rewards()[seat] != -1:
            raise ValueError("no capture")
        lines.append((x, y, answer, win))
    if not lines:
        raise ValueError("missing defensive choices")
    return sorted(lines)


def exercises(c):
    out = []
    for risk in c.signals:
        k = risk.source
        for z in risk.results:
            lines = replies(c.root, c.old, k, z, 0)
            if lines != replies(c.root, c.old, k, z, 1):
                raise ValueError("different response after swapping seats")
            out.append({"label": f"{cell(k)} 是工兵 · 原着{RESULT[z]}", "lines": lines})
    return out


def item(job, row, extra, model):
    g, i, version, r = job
    if extra["game"] != i:
        raise ValueError("different game")
    if not row["nodes"]:
        return None
    h = r["events"]
    own = private_setup(r["board"], 0)
    actor = report.search.pe.controller(version).actor
    c = report.verify_node(actor, own, r["first"], h, row["nodes"][""])
    t = len(c.root.history)
    chosen = model.decide("timing", row["nodes"])
    lines = []
    for key in (*KEYS, chosen, extra["key"]):
        if key == "later":
            d = extra["branch"]
            text = h[: d["at"]] + d["suffix"]
            score = extra["score"]
        else:
            text = data.path(h, row, key)
            score = data.outcome(row, key)
        if text[:t] != h[:t] or score != report.arena.result(
            r["board"], r["first"], text
        ):
            raise ValueError("mismatched display")
        lines.append({"moves": text, "score": score})

    def name(m):
        return f"{NAMES[c.root.board[m[0]]]} {cell(m[0])} → {cell(m[1])}"

    note = f"原着{name(c.old)}。回防改走{name(c.move)}。"

    def when(k):
        return f"第 {row['nodes'][k]['at'] + 1} 手" if k in row["nodes"] else "无"

    explain = f"第二次机会，等待后{when('0')}，回防后{when('1')}。模型选了「{LABELS[KEYS.index(chosen)]}」。"
    protect = timing_pressure.decision(model, own, r["first"], h, row)
    if protect != chosen:
        explain += f"保留进攻版改选「{LABELS[KEYS.index(protect)]}」。"
    if extra["key"] == "later":
        explain += f"保留机会到第 {extra['node']['at'] + 1} 手才回防。"
    label = f"{g} · 第 {i} 局 · 第 {t + 1} 手"
    order = (
        (g, i) != ("135", 32),
        g != "136",
        -abs(lines[4]["score"] - lines[0]["score"]),
        g,
        i,
    )
    return (
        order,
        (i, 0, label, note, explain),
        {"at": t, "own": own[30:], "games": lines, "examples": exercises(c)},
    )


def page(
    items,
    *,
    title="回防要等到哪一步？",
    number=136,
    labels=LABELS,
    footer="机器对照。立即回防只改第一次，等待一次只改第二次。两次回防会在新局面再判断。两步模型用预计终局分差选着。保留机会版跳过让师长、军长、司令或炸弹主动碰暗子的防守，遇到其余提议时回防一次。保留进攻版会优先保留有机会下一步夺旗的进攻，只有部分战果才会打通铁路时生效。自救练习只演示假想工兵和选定战果，不能据此判断原阵。",
):
    html = study.page(
        items,
        title=title,
        number=number,
        labels=labels[:4],
        footer=footer,
    )
    replacements = [
        (
            f'<button id="sustain">{labels[3]}</button>',
            f'<button id="sustain">{labels[3]}</button><button id="learned">{labels[4]}</button><button id="later">{labels[5]}</button>',
        ),
        ('"candidate", "sustain"]', '"candidate", "sustain", "learned", "later"]'),
        (
            json.dumps(labels[:4], ensure_ascii=False),
            json.dumps(labels, ensure_ascii=False),
        ),
        ("pack.games[4]", "pack.games[6]"),
        ("version===4", "version===6"),
        ("version !== 4", "version !== 6"),
        ("version===6?0:4", "version===6?0:6"),
        ("version=baseline[1]!==next[1]||baseline[2]!==next[2]?3:2;", "version=4;"),
        (
            '    $("sustain").onclick=',
            '    $("learned").onclick=()=>{version=4;update(games[study].at)};\n    $("later").onclick=()=>{version=5;update(games[study].at)};\n    $("sustain").onclick=',
        ),
    ]
    for a, b in replacements:
        if a not in html:
            raise ValueError("display template changed")
        html = html.replace(a, b)
    return html


def run(sets, fit, output):
    report.arena.search.setup()
    model = report.rd.Policy.load(json.loads(fit.read_text())["model"])
    items = []
    for runs, source, latefile, known in sets:
        for (job, row), extra in zip(
            report.strong(runs, source, known), report.feed(latefile), strict=True
        ):
            p = item(job, row, extra, model)
            if p:
                items.append(p)
    with output.open("x") as f:
        f.write(page(items))
    print(
        len(items),
        "games",
        sum(len(e["lines"]) for _, _, p in items for e in p["examples"]),
        "replies",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("fit", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--run", dest="runs", action="append", nargs=2, required=True)
    p.add_argument("--known", nargs=2, type=Path, required=True)
    p.add_argument("--held", nargs=3, type=Path, required=True)
    args = p.parse_args()
    run(
        [
            (args.runs, *args.known, True),
            ([("136", args.held[0])], *args.held[1:], False),
        ],
        args.fit,
        args.output,
    )
