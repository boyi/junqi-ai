"""Three public computer exercises. Only one deployment is included."""

import argparse
from pathlib import Path

import torch

from junqi.envs.game import private_setup
from junqi.search import outlast
from scripts import horizon_eval as ev
from scripts import horizon_report as report
from scripts import outlast_study as page

NOTES = {
    ("150", 86): (
        "团长走哪条路？",
        "团长从 C4 到 B3，再进 B2 吃子，守到和棋。改走 D5 后，团长从 E4 经 F4 到 F3，下一手被吃，最后排长也没能守住。",
    ),
    ("149", 81): (
        "动团长还是动旅长？",
        "团长从 C2 上 B1，转往 B3，最终在 B1 吃掉对方最后一枚可动棋。旅长从 L5 走 K5，反而把胜棋走成和棋。",
    ),
    ("151b", 24): (
        "谁更需要行营？",
        "工兵先走，E1 的排长马上被吃。先让排长躲进行营 E2，再去 D3，最终连续 70 手没有交战，守和。",
    ),
}

PANEL = """
      <div id="tally">
        <strong>四批抽样中，几次选了保子？</strong>
        <div id="votes"></div>
        <small>每批 12 套相容暗阵。深色选保子，浅色选原着。</small>
      </div>
      <div class="row"><button id="fight">跳到下一次交战</button></div>
"""
STYLE = """
    #tally { margin: 14px 0; border-top: 1px solid #94b4a9; padding: 10px 0 0; }
    #votes div { display:grid; grid-template-columns: 6em repeat(4,1fr) 3em;
                 align-items:center; gap:5px; margin:7px 0; font-size:14px; }
    #votes i { background:#e6ddd0; height:12px; border-radius:3px; }
    #votes i.picked { background:#18594d; }
    #votes b { text-align:right; font-variant-numeric:tabular-nums; }
"""
VOTES = """
    function tally(pack) {
      const panel = $("votes");
      panel.replaceChildren();
      ["151 短搜", "延长搜索", "152 双重检查"].forEach((name,j)=>{
        const row=document.createElement("div"), values=pack.votes[j];
        row.textContent=name;
        values.forEach((v,k)=>{
          const item=document.createElement("i");
          item.className=v ? "picked" : "";
          item.title="第 " + (k+1) + " 批选" + (v ? "保子" : "原着");
          row.append(item);
        });
        const count=document.createElement("b");
        count.textContent=values.filter(Boolean).length+" / 4";
        row.append(count);
        panel.append(row);
      });
    }
    $("fight").onclick=()=>{
      const h=games[study].games[version].moves;
      const t=h.findIndex((e,i)=>i>=at && e[3]);
      update(t<0 ? h.length : t+1);
    };
"""


def enhance(html):
    changes = [
        ("</style>", STYLE + "</style>"),
        ("<article>", PANEL + "<article>"),
        ("    function ask()", VOTES + "    function ask()"),
        ('$("review").hidden = false;', '$("review").hidden = false; tally(pack);'),
        (
            '$("board").innerHTML = svg;',
            """$("board").innerHTML = svg;
        const combat = g.moves.some((e,i)=>i>=at && e[3]);
        $("fight").disabled=done;
        $("fight").textContent=combat ? "跳到下一次交战" : "后续无交战，查看终局";""",
        ),
    ]
    for old, new in changes:
        if html.count(old) != 1:
            raise ValueError("incompatible study template")
        html = html.replace(old, new)
    return html


@torch.no_grad()
def pack(g, r, forecasts, models):
    b, f, h, t = g["board"], g["first"], g["events"], r["at"]
    x = report.direct(g, r, models)
    votes = []
    for z, seed in zip(forecasts, ev.outcome_seeds.SEEDS, strict=True):
        report.validate(r, z, seed)
        choices = report.selections(z, x)
        votes.append([choices[k] for k in ("151", "adaptive", "both")])
    alt = outlast.Player(ev.runner.ev.web.player, extend=True)
    args = (alt, b, f)
    line, y = page.ev.arena.play(*args, 0, prefix=h[:t])
    if (
        page.ev.arena.play(*args, 1, prefix=h[:t]) != (line, y)
        or line[t][1:3] != r["offer"]["move"]
        or y != r["score"]
        or h[t][1:3] != r["offer"]["old"]
        or r["base"] != g["score"]
    ):
        raise ValueError("unverified exercise")
    old = page.arm(b, f, h, g["score"])
    new = page.arm(b, f, line, y)
    return {
        "at": t,
        "own": private_setup(b, 0)[30:],
        "votes": list(zip(*votes, strict=True)),
        "games": [old, new, new if votes[0][-1] else old],
    }


def run(source, forecasts, folder, output):
    ev.runner.setup(folder)
    rows = report.read(forecasts)
    packs = {}
    for g, r in ev.rows(source):
        key = g["group"], g["game"]
        if key not in NOTES:
            continue
        if key in packs:
            raise ValueError("duplicate game")
        selected = [z for z in rows if (z["group"], z["game"]) == key]
        packs[key] = pack(g, r, selected, ev.runner.models["3"])
    studies = [
        (n, 0, name, text, f"{group} 第 {i} 局 · 第三栏采用第一批的选择。")
        for n, ((group, i), (name, text)) in enumerate(NOTES.items(), 1)
    ]
    html = page.render(
        [packs[k] for k in NOTES],
        studies=studies,
        title="这一步，能经得住反击吗？",
        number=152,
        labels=("140 原着", "保子", "152 选择"),
        footer="机器对局。152 在短搜后继续检查反击，并核对落子后的估值。四次抽样共用同一局面。",
    )
    with output.open("x") as out:
        out.write(enhance(page.exercise(html, defence=True)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("source", "forecasts", "folder", "output"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
