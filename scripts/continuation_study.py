"""Offline selector for all four lines at each held-out decision. No enemy layout."""

import argparse
import json
from pathlib import Path

import torch

from junqi.envs.game import private_setup, reconstruct
from junqi.models import regroup_value as model
from scripts import continuation_eval as ev
from scripts import continuation_games as games
from scripts import fit_continuation as fit
from scripts import regroup_search as search
from scripts import regroup_transfer as transfer
from scripts.assault_study import render

NAMES = [
    "空",
    "工兵",
    "排长",
    "连长",
    "营长",
    "团长",
    "旅长",
    "师长",
    "军长",
    "司令",
    "炸弹",
    "地雷",
    "军旗",
]
LABELS = ("快速原着", "快速换着", "搜索原着", "搜索换着")


def cell(z):
    return chr(65 + z // 5) + str(1 + z % 5)


def entry(i, r, heads):
    d = r["case"]
    t = d["t"]
    prefix = r["events"][:t]
    b, first = r["board"], r["first"]
    x = fit.public_case(search.reserve.player.actor, b, first, prefix, d)
    estimates = [heads[m].score(x)[0] for m in model.MODES]
    args = b, first, prefix, d["moves"]
    fast = games.branches(*args)
    if fast != games.branches(*args, seat=1):
        raise ValueError("rotated fast line differs")
    strong = [(r["events"], r["score"]), (r["line"], r["after"])]
    gains = [fit.reward(*args, lines) for lines in (fast, strong)]
    own = private_setup(b, 0)
    v = reconstruct(own, 0, first, prefix)

    def describe(move):
        start, end = move
        return f"{NAMES[v.board[start]]} {cell(start)} → {cell(end)}"

    a, z = map(describe, d["moves"])

    def pick(q):
        return "换着" if q > 0 else "原着"

    def effect(q):
        return "持平" if not q else f"{'多' if q > 0 else '少'}得 {abs(q):g} 分"

    u, w = estimates
    group = r["n"] + 1
    note = (
        group,
        0,
        f"第 {i} 局 · 第 {t + 1} 手 · {z}",
        f"原着为{a}，换着为{z}。快速回报模型选{pick(u)}（{u:+.3f}），搜索回报模型选{pick(w)}（{w:+.3f}）。",
        f"换着后，快速续弈{effect(gains[0])}，搜索续弈{effect(gains[1])}。",
    )
    pack = {
        "at": t,
        "own": own[30:],
        "games": [{"moves": line, "score": score} for line, score in fast + strong],
    }
    key = (not (gains[1] and pick(u) != pick(w)), not gains[1], i)
    return key, note, pack


def page(entries):
    if not entries:
        raise ValueError("no eligible decisions")
    _, notes, packs = zip(*sorted(entries, key=lambda e: e[0]), strict=True)
    html = render(
        packs,
        studies=notes,
        title="换一着，能多得几分？",
        number=126,
        labels=LABELS[:3],
        footer="独立测试中的全部候选局面，模型意见不同且搜索结果有变化的排在前面。括号内是预测的换着分差。快速续弈用双方无搜索 061，搜索续弈用带搜索的 124 和 061。每局胜、和、负计 1、0.5、0 分。",
    )
    changes = [
        (
            '<button id="candidate">搜索原着</button>',
            '<button id="candidate">搜索原着</button><button id="other">搜索换着</button>',
        ),
        (
            '["original", "camp", "candidate"]',
            '["original", "camp", "candidate", "other"]',
        ),
        ('"搜索原着"][k]', '"搜索原着", "搜索换着"][k]'),
        (
            '$("prev").onclick =',
            '$("other").onclick = () => { version = 3; update(games[study].at); };\n    $("prev").onclick =',
        ),
        (
            "</style>",
            """#versions {display:grid;grid-template-columns:1fr 1fr;gap:6px}
        #versions button {width:auto;display:flex;align-items:center;justify-content:center;gap:10px;padding:9px 3px}
        #versions small {margin:0}
        @media(max-width:414px) {
          #versions button {display:block;font-size:14px}
          #versions small {margin-top:1px}
          h1 {font-size:21px}
        }
      </style>""",
        ),
    ]
    for target, new in changes:
        if html.count(target) != 1:
            raise ValueError("incompatible replay template")
        html = html.replace(target, new)
    return html


@torch.no_grad()
def run(path, output, weights):
    transfer.setup()
    heads = ev.readers(json.loads(weights.read_text()))
    with path.open() as f:
        rows = list(map(json.loads, f))
    ev.validate(rows, ev.fresh.schedule(ev.POOLS, ev.SEED, ev.COUNT))
    entries = [entry(i, r, heads) for i, r in enumerate(rows, 1) if "case" in r]
    html = page(entries)
    with output.open("x") as f:
        f.write(html)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--weights", type=Path, default=model.MODEL)
    run(**vars(p.parse_args()))
