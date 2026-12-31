"""Three complete trajectories, with the actual opponent response between choices."""

import argparse
from pathlib import Path

import torch

from junqi.envs.game import private_setup, reconstruct
from scripts import regroup_search as search
from scripts import replan_eval as evaluation
from scripts.assault_study import render
from scripts.continuation_study import NAMES, cell

LABELS = ("原着", "改一步", "改两步")


def entry(row, extra, policies, old):
    root, reply = evaluation.validate(row, extra, search.reserve.player.actor)
    if not reply:
        return None
    own = private_setup(row["board"], 0)
    t = root["t"]
    b = row["line"]
    v = reconstruct(own, 0, row["first"], b[:t])
    u = reconstruct(own, 0, row["first"], b[: t + 2])

    def action(view, m):
        a, j = m
        return f"{NAMES[view.board[a]]} {cell(a)} → {cell(j)}"

    first = action(v, root["moves"][1])
    _, i, j = b[t + 1][:3]
    alt = action(u, reply["moves"][1])
    change = evaluation.pick(root, reply, policies["reply"])
    both = evaluation.pick(root, reply, policies["both"])
    source = "回归" if old else "新阵"
    text = f"第 {t + 1} 手若改走{first}，对方走 {cell(i)} → {cell(j)}。第 {t + 3} 手可以继续走{action(u, reply['moves'][0])}，也可以走{alt}。"
    note = f"保留 126 第一步选「{LABELS[change]}」，两步一起学选「{LABELS[both]}」。"
    title = f"{source}第 {extra['i']} 局 · {alt}"
    if (
        extra.get("backup")
        and not evaluation.search.scan(search.reserve.player.actor, row)[1]
    ):
        title += " · 递补实验"
    lines = []
    for path in range(3):
        events, score = evaluation.trajectory(row, extra, path)
        lines.append({"moves": events, "score": score})
    pack = {"at": t, "own": own[30:], "games": lines}
    return (row["n"] + 1, 0, title, text, note), pack


def page(entries):
    if not entries:
        raise ValueError("no second comparison")
    notes, packs = zip(*entries, strict=True)
    html = render(
        packs,
        studies=notes,
        title="对方回应后，还走炸弹吗？",
        number=127,
        labels=LABELS,
        footer="带搜索的机器对局。只列有第二次备选的局面。原着沿用 124。改一步先调另一枚棋子，改两步还会在对方回应后再次调整。第二处选择只适用于后两条路线。",
    )
    substitutions = [
        (
            '<div aria-live="polite" id="readout">',
            """<div class="row" id="decision"><button id="one">第一步</button><button id="two">回应后</button></div>
        <div aria-live="polite" id="readout">""",
        ),
        (
            "fork = at === pack.at,",
            "fork = at === pack.at || (version > 0 && at === pack.at + 2),",
        ),
        (
            '$("pivot").textContent = "第 " + (pack.at + 1) + " 手分叉";',
            """$("pivot").textContent = "第 " + (pack.at + 1) + "、" + (pack.at + 3) + " 手";
      $("one").textContent = "第 " + (pack.at + 1) + " 手 · 初选";
      $("two").textContent = "第 " + (pack.at + 3) + " 手 · 回应后";
      $("one").setAttribute("aria-pressed", at === pack.at);
      $("two").setAttribute("aria-pressed", version > 0 && at === pack.at + 2);""",
        ),
        (
            '$("original").onclick =',
            """$("one").onclick = () => update(games[study].at);
    $("two").onclick = () => {
      if (!version) version = 1;
      update(games[study].at + 2);
    };
    $("original").onclick =""",
        ),
        (
            "if (at === end || at === pack.at) stop();",
            "if (at === end || at === pack.at || (version > 0 && at === pack.at + 2)) stop();",
        ),
    ]
    for k in (1, 2):
        trigger = f"version = {k};\n      update(games[study].at);"
        substitutions.append(
            (
                trigger,
                f"""const pivot = games[study].at;
      const keep = version > 0 && at === pivot + 2;
      version = {k};
      update(keep ? pivot + 2 : pivot);""",
            )
        )
    for target, new in substitutions:
        if html.count(target) != 1:
            raise ValueError("replay template changed")
        html = html.replace(target, new)
    return html


@torch.no_grad()
def run(source, changes, output, archive):
    search.setup()
    policies = evaluation.policies()
    entries = []
    for old, paths in ((False, (source, changes)), (True, archive)):
        if paths:
            for r, s in evaluation.load(*paths, old):
                if item := entry(r, s, policies, old):
                    entries.append(item)
    html = page(entries)
    with output.open("x") as f:
        f.write(html)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("source", "changes", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--archive", nargs=2, type=Path)
    run(**vars(parser.parse_args()))
