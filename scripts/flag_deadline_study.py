"""Last quiet ply. Publish only own ranks, visible events and explicit hypotheses."""

import argparse
import json
from pathlib import Path

import torch

from junqi.challenge119 import reverse
from junqi.envs.game import private_setup, reconstruct
from scripts import flag_deadline_eval as ev
from scripts.assault_study import render
from scripts.continuation_study import NAMES, cell


def position(row, case):
    t = case["at"]
    b, first, h = row["board"], row["first"], row["events"][:t]
    if "last" in case:
        # The last public ply is an alternative, in the defender's orientation.
        if first ^ (t % 2):
            b = [-x for x in reversed(b)]
            first = 1 - first
            h = [list(reverse(e)) for e in h]
        h[-1] = case["last"]
    v = reconstruct(private_setup(b, 0), 0, first, h)
    if len(h) != t or v.quiet != 69 or first != t % 2:
        raise ValueError("expected a final quiet turn")
    return b, first, h, v


def pack(board, first, h, row, old, option):
    lines = []
    expected = {
        "base": old,
        "single": option.move,
        "quiet": option.move if option.backed() else old,
    }
    for name, m in expected.items():
        score, events = row[name]
        if (
            tuple(events[0][1:3]) != m
            or ev.report.score({"board": board, "first": first}, h + events) != score
        ):
            raise ValueError("unverified line")
        lines.append({"moves": h + events, "score": score})
    if lines[2] != lines[int(option.backed())]:
        raise ValueError("inconsistent strategy")
    return {"at": len(h), "games": lines, "own": private_setup(board, 0)[30:]}


def studies(data, case):
    alternative = "last" in case
    g, i = case["key"] if alternative else (case["group"], case["game"])
    version, rows = data[g]
    b, first, h, v = position(rows[i - 1], case)
    old = tuple(case["base"][1][0][1:3])
    actor = ev.pe.controller("119" if alternative else version).actor
    option = ev.escape(actor, v, old)
    if not option:
        raise ValueError("no offer")
    d = option.danger
    if [q["assumed"] for q in case["variants"]] != list(d.support):
        raise ValueError("incomplete set of ranks")
    title = f"{g} · 第 {i} 局" + ("攻旗变题" if alternative else "原局")
    note = f"已连续 69 手未交战。{NAMES[v.board[old[0]]]}从 {cell(old[0])} 进攻 {cell(old[1])}，若对方是{'、'.join(NAMES[k] for k in d.ranks)}，对手下一手就能夺旗。走到空位可保和。"
    explain = f"危险军衔的序列估计为 {d.weight:.1%}，交战估计为 {option.contact:.1%}，占可行军衔 {len(d.ranks)}/{len(d.support)}。"
    explain += "综合判断选择保和。" if option.backed() else "综合判断保留原着。"
    yield title, note, explain, pack(b, first, h, case, old, option)
    for x in case["variants"]:
        rank = x["assumed"]
        board = ev.report.ck.draw(v, d, rank, 13300 + rank)
        name = f"{g} · {i} · 假设 {cell(d.cell)} 是{NAMES[rank]}"
        yield (
            name,
            note,
            "假想阵仅供复盘。" + explain,
            pack(board, first, h, x, old, option),
        )


@torch.no_grad()
def run(runs, regular, pressure, output):
    ev.arena.search.setup()
    data = ev.pe.ev.datasets(runs)
    # This study is about the searched archive. Exclude the fast-policy corpus.
    entries = (
        json.loads(regular.read_text())["cases"]
        + json.loads(pressure.read_text())["searched"]["cases"]
    )
    groups = [list(studies(data, c)) for c in entries]
    items = [x[0] for x in groups] + [item for x in groups for item in x[1:]]
    if not items:
        raise ValueError("empty study")
    page = render(
        [x[3] for x in items],
        studies=[(k, 0, *x[:3]) for k, x in enumerate(items, 1)],
        title="旗前该吃，还是保和？",
        number=133,
        labels=("原版", "单一估计", "综合判断"),
        footer="机器复盘。连续 70 手未交战即和棋，无棋可走优先判负。攻旗变题替换了对手上一手。假想阵与原有观察一致，三种策略在同一套阵上对照。估计值只用于判断来子身份。",
    )
    with output.open("x") as f:
        f.write(page)
    print(len(entries), "positions", len(items), "studies")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    ev.pe.ev.inputs(p)
    for name in ("regular", "pressure", "output"):
        p.add_argument(name, type=Path)
    run(**vars(p.parse_args()))
