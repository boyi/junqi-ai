"""Replay decisions from one or more matched runs without exposing enemy setups."""

import argparse
import json
from pathlib import Path

import torch

from junqi.envs.game import private_setup, reconstruct
from scripts import return_audit as audit
from scripts import return_cover as cover
from scripts import return_eval as ev
from scripts.assault_study import render
from scripts.continuation_study import NAMES, cell


def display(group):
    if group not in (*ev.SCHEDULE, "126", "127", "128"):
        raise ValueError("unknown group")
    return {"extra": "123 补充", "129": "新阵"}.get(group, group + " 旧阵")


def defence_entries(data, records, group, actor):
    """An optional, independent comparison. Do not count it as a return."""
    if group not in ev.SCHEDULE:
        raise ValueError("119 controls required")
    for rec in records:
        if not (line := rec["line"]):
            continue
        i = rec["game"]
        if not 1 <= i <= len(data):
            raise ValueError("defence outside schedule")
        r = data[i - 1]
        t = line["ply"] - 1
        own = private_setup(r["board"], 0)
        v = reconstruct(own, 0, r["first"], r["events"][:t])
        m = tuple(r["events"][t][1:3])
        defence = cover.protection(actor, v, m)
        if (
            not defence
            or tuple(line["old"]) != m
            or tuple(line["new"]) != defence.move
            or line["events"][:t] != r["events"][:t]
            or tuple(line["events"][t][1:3]) != defence.move
            or ev.result(r["board"], r["first"], line["events"]) != line["score"]
        ):
            raise ValueError("wrong defensive branch")
        a, b = m
        x, y = defence.move
        tag = f"{display(group)} · 第 {i} 局 · 炸弹回防"
        text = f"第 {t + 1} 手，{cell(v.history[-1][2])} 的敌子已确定是司令。原着{NAMES[v.board[a]]} {cell(a)} → {cell(b)}，改用炸弹 {cell(x)} → {cell(y)}。"
        note = "按原着，对方有四轮内取胜的路线。回防后能守过四轮，之后仍可能输棋。这次单独测试防守，不计入折返结果。"
        lines = [{"moves": d["events"], "score": d["score"]} for d in (r, line)]
        yield (
            (False, True, False, group, i, t),
            (r["n"] + 1, 0, tag, text, note),
            {"at": t, "own": own[30:], "games": lines, "defence": True},
        )


def entries(data, results, group):
    for i, branches in results.items():
        r = data[i - 1]
        for tag, branch in branches.items():
            o = audit.unpack(branch["offer"])
            t = o.ply - 1
            own = private_setup(r["board"], 0)
            v = reconstruct(own, 0, r["first"], r["events"][:t])
            label = "第二次" if tag == "late" else "第一次"
            name = f"{display(group)} · 第 {i} 局 · {label}折返"
            a, b = o.old
            x, y = o.new
            text = f"第 {t + 1} 手，原着是{NAMES[v.board[a]]} {cell(a)} → {cell(b)}，备选是{NAMES[v.board[x]]} {cell(x)} → {cell(y)}。"
            if o.late:
                note = (
                    "另一枚棋已经走回原位。这时再换着，检验等到第二次折返才干预的效果。"
                )
            elif o.counts is None:
                note = "这局没有完整预演。两种预测方案均保留原着。"
            else:
                actual = "的确" if audit.closes(r["events"], o.ply) else "没有"
                note = f"按原着，下一回合{actual}出现连续折返。"
                if o.clears:
                    note += f"这一步能给更高级的军官让路。{ev.plan.DRAWS} 套预演中，有 {o.counts[2]} 套出现了这步跟进。"
            note_data = (r["n"] + 1, 0, name, text, note)
            lines = [{"moves": d["events"], "score": d["score"]} for d in (r, branch)]
            pack = {
                "at": t,
                "own": own[30:],
                "games": lines,
                "counts": o.counts,
                "late": o.late,
                "forecast": int(o.accept("forecast")),
                "intent": int(o.accept("intent")),
            }
            key = (
                not (o.accept("intent") and r["score"] != branch["score"]),
                r["score"] == branch["score"],
                group != "129",
                group,
                i,
                t,
            )
            yield key, note_data, pack


def page(items):
    if not items:
        raise ValueError("no decisions to replay")
    _, notes, packs = zip(*sorted(items, key=lambda a: a[0]), strict=True)
    html = render(
        packs,
        studies=notes,
        title="退回原位，还是换一步？",
        number=129,
        labels=("原着", "换着", "此前四手"),
        footer="带搜索的 061。只列通过检查的备选。旧阵用于回归，新阵单独检验。两枚棋依次空走又原路退回，期间双方都未交战，计为一次连续折返。预演次数不代表胜率。",
    )
    changes = [
        ("均为带搜索的 061。", "对手均为带搜索的 061。"),
        ("version = 2,", "version = 0,"),
        (
            "study = e.target.selectedIndex;",
            "study = e.target.selectedIndex; version = 0;",
        ),
        ('["original", "camp", "candidate"]', '["original", "camp"]'),
        (
            "      version = 2;\n      update(games[study].at);",
            "      update(games[study].at - 4);",
        ),
        (
            '<div aria-live="polite" id="readout">',
            """<div id="pred">
         <div id="rates">
           <div>原着 <progress max="8" id="p0" aria-label="原着预计折返次数"></progress><span id="n0"></span></div>
           <div>换着 <progress max="8" id="p1" aria-label="换着预计折返次数"></progress><span id="n1"></span></div>
         </div>
         <div id="verdict"></div>
         </div>
         <div aria-live="polite" id="readout">""",
        ),
        (
            "</style>",
            """
          #pred{background:#e4ebdf;padding:10px 14px;border-radius:12px;color:#244d40;font-size:14px}
          #rates>div{display:grid;grid-template-columns:2.5em 1fr 3em;align-items:center;gap:8px}
          #rates span{text-align:right;font-variant-numeric:tabular-nums}
          #rates progress{width:100%;min-width:0;accent-color:#187765}
          #rates #p0{accent-color:#b7642e}
          #verdict{font-weight:650}
          #rates:not([hidden]){margin-bottom:6px}
          #candidate{flex:0.9}
          @media(max-width:370px){#pred{padding:8px;font-size:13px}#versions button{padding-inline:1px}}
          </style>""",
        ),
        (
            '      $("board").innerHTML = svg;',
            """      $("board").innerHTML = svg;
      $("rates").hidden = !pack.counts;
      if(pack.counts) for(const k of [0,1]){
        $("p"+k).value=pack.counts[k];
        $("n"+k).textContent=pack.counts[k]+" / 8";
      }
      const pick=["保留","换着"];
      $("verdict").textContent=pack.defence ? "独立防守实验 · 炸弹回防" :
        pack.late ? "等到第二次折返才干预 · 换着" :
        "能让路就保护 · "+pick[pack.forecast]+"　预演让路 · "+pick[pack.intent];""",
        ),
        ('<div id="rates">', '<div id="rates"><strong>预演中连续折返的次数</strong>'),
    ]
    for before, after in changes:
        if html.count(before) != 1:
            raise ValueError("changed replay template")
        html = html.replace(before, after)
    return html


@torch.no_grad()
def run(output, inputs, defences=()):
    ev.search.setup()
    items = []
    for group, source, path in inputs:
        data, version = ev.rows(Path(source), group)
        with Path(path).open() as f:
            results = audit.validate(data, version, map(json.loads, f))
        items.extend(entries(data, results, group))
    for group, source, path in defences:
        data, _ = ev.rows(Path(source), group)
        with Path(path).open() as f:
            items.extend(
                defence_entries(
                    data, map(json.loads, f), group, ev.controller("119")[0].actor
                )
            )
    html = page(items)
    with output.open("x") as f:
        f.write(html)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument(
        "--run",
        dest="inputs",
        action="append",
        nargs=3,
        required=True,
        metavar=("GROUP", "SOURCE", "BRANCHES"),
    )
    p.add_argument(
        "--cover",
        dest="defences",
        action="append",
        nargs=3,
        default=[],
        metavar=("GROUP", "SOURCE", "COVER"),
    )
    run(**vars(p.parse_args()))
