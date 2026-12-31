"""How often would new test moves change if we used just one draw per opening?"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from junqi.envs.game import private_setup, reconstruct
from junqi.models import regroup_value as model
from scripts import fit_worlds as fit
from scripts import regroup_search as search
from scripts import worlds128_eval as evaluation
from scripts.assault_study import render
from scripts.continuation_study import NAMES, cell

REPEATS = 4096


def rescore(x, gains, new):
    """Every column is a separate ridge head. Same draw for all tests of one head."""
    if gains.ndim != 2 or gains.shape[0] != len(x) or not gains.shape[1]:
        raise ValueError("invalid training draws")
    index = np.random.default_rng(12803).integers(
        gains.shape[1], size=(len(x), REPEATS)
    )
    sampled = gains[np.arange(len(x))[:, None], index]
    c, s, w = model.estimate(x, sampled)
    return model.design(new, c, s) @ w


def entry(i, row, heads, pair, q):
    old = heads["126"].prefer(pair)
    gain, _ = heads["128"].score(pair)
    selected = gain > 0
    t = row["case"]["t"]
    own = private_setup(row["board"], 0)
    v = reconstruct(own, 0, row["first"], row["events"][:t])

    def label(move):
        a, b = move
        return f"{NAMES[v.board[a]]} {cell(a)} → {cell(b)}"

    a, b = map(label, row["case"]["moves"])
    k = int((q > 0).sum())
    text = f"第 {t + 1} 手，原着是{a}，换着是{b}。"
    rate = f"重抽暗阵训练 {len(q):,} 次，其中 {k:,} 次选择换着（{100 * k / len(q):.1f}%）。"
    note = row["n"] + 1, 0, f"第 {i} 局 · {b}", text, rate
    lines = [
        {"moves": row[m], "score": row[r]}
        for m, r in (("events", "score"), ("line", "after"))
    ]
    pack = {
        "at": t,
        "own": own[30:],
        "games": lines,
        "old": int(old),
        "chosen": int(selected),
        "draws": "".join("1" if f else "0" for f in q > 0),
    }
    result = (int(selected) - int(old)) * (row["after"] - row["score"])
    print(i, int(old), int(selected), result, round(gain, 4), k)
    return (not result, old == selected, abs(k - len(q) / 2), i), note, pack


def page(entries):
    if not entries:
        raise ValueError("no choices")
    _, notes, packs = zip(*sorted(entries, key=lambda a: a[0]), strict=True)
    html = render(
        packs,
        studies=notes,
        number=128,
        title="换批暗阵，走法会变吗？",
        labels=("原着", "换着", "重抽一次"),
        footer="带搜索的机器对局。仅列有候选的对局。两版得分不同的排在前面。126 学原局结果，128 学四套相容暗阵的平均分差。重抽时每个训练局面从四套暗阵中取一套，用预先重训的模型选择走法。当前对局的棋子和对手保持不变。换着比例不代表胜率。",
    )
    edits = [
        (
            '<div id="line"></div>',
            '<div id="line"></div><progress id="mass" aria-label="重抽后换着的比例" max="1"></progress>',
        ),
        ("version = 2,", "version = games[0].chosen, drawIndex = -1,"),
        ('["original", "camp", "candidate"]', '["original", "camp"]'),
        ('<button id="candidate">重抽一次</button>', ""),
        (
            '<div class="row" id="versions"',
            '''<div class="row" id="policies">
          <button id="prior">126</button><button id="mean">128</button>
          <button id="candidate">重抽一次</button>
        </div>
        <div role="status" id="sample"></div>
        <div class="row" id="versions"''',
        ),
        (
            "</style>",
            """#policies button{font-size:15px;padding:9px 1px;flex:1;min-width:0}
        #mass{display:block;width:100%;accent-color:#b26018;height:10px;margin-top:5px}
        #sample{font-size:14px;line-height:1.6;color:#215447}
        #versions button{width:auto;flex:1}
        @media(max-width:460px){h1{font-size:20px}#policies button{font-size:13px}}
        </style>""",
        ),
        (
            "      study = e.target.selectedIndex;",
            """      study = e.target.selectedIndex;
      version = games[study].chosen;
      drawIndex = -1;""",
        ),
        (
            '      $("board").innerHTML = svg;',
            """      $("board").innerHTML = svg;
      const labels = ["原着","换着"];
      $("prior").textContent = "126 · " + labels[pack.old];
      $("mean").textContent = "128 · " + labels[pack.chosen];
      $("mass").value = (pack.draws.split("1").length - 1) / pack.draws.length;
      const msg = drawIndex < 0 ? "当前查看" : "第 " + (drawIndex+1) + " 次重抽选择";
      $("sample").textContent = msg + labels[version];""",
        ),
        (
            '    $("original").onclick = () => {',
            """    function routeChoice(key) {
      drawIndex = -1;
      version = games[study][key];
      update(games[study].at);
    }
    $("prior").onclick = () => routeChoice("old");
    $("mean").onclick = () => routeChoice("chosen");
    $("original").onclick = () => {
      drawIndex = -1;""",
        ),
        ("      version = 1;", "      drawIndex = -1; version = 1;"),
        (
            "      version = 2;",
            """      const variants = games[study].draws;
      drawIndex = (drawIndex + 1) % variants.length;
      version = Number(variants[drawIndex]);""",
        ),
    ]
    for a, b in edits:
        if html.count(a) != 1:
            raise ValueError("changed replay template")
        html = html.replace(a, b)
    return html


@torch.no_grad()
def run(source, archive, samples, test, output, version, weights):
    x, _, gains, mass = fit.dataset(source, archive, samples)
    if fit.fit_means(x, gains, mass) != json.loads(weights.read_text()):
        raise ValueError("sampling or training inputs changed")
    heads = evaluation.readers(weights)
    with test.open() as f:
        rows = list(map(json.loads, f))
    evaluation.schedule(rows, version)
    cases = []
    for i, row in enumerate(rows, 1):
        pair = evaluation.checked(row, search.reserve.player.actor)
        if pair is not None:
            cases.append((i, row, pair))
    if not cases:
        raise ValueError("no decisions")
    new, sign = model.differences(heads["128"].net, [pair for _, _, pair in cases])
    if not (sign == 1).all():
        raise ValueError("not bomb first")
    q = rescore(x, gains[:, :, 1], new)
    entries = [
        entry(i, r, heads, pair, row)
        for (i, r, pair), row in zip(cases, q, strict=True)
    ]
    use = q > 0
    print("switches", int((use.any(1) & ~use.all(1)).sum()), "of", len(cases))
    print("middle", int(((use.mean(1) >= 0.25) & (use.mean(1) <= 0.75)).sum()))
    a = np.array([r["score"] for _, r, _ in cases])
    b = np.array([r["after"] for _, r, _ in cases])
    print(
        "total gain over 124, quantiles",
        np.quantile((b - a) @ use, [0.025, 0.5, 0.975]),
    )
    with output.open("x") as f:
        f.write(page(entries))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("source", "archive", "samples", "test", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--version", type=int, choices=evaluation.SIZES, default=128)
    p.add_argument("--weights", type=Path, default=evaluation.MODEL)
    run(**vars(p.parse_args()))
