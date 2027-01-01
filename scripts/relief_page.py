"""One observer, the original pair, and twelve independently replayed enemy armies."""

import argparse
import json
from pathlib import Path

from scripts import relief_worlds as worlds
from scripts import rival_eval as trial
from scripts.assault_study import render
from scripts.entry_study import exercise
from scripts.relief_rows import inputs

CASES = {("145", 19): "炸弹接应，还是撤回师长？", ("142", 80): "谁该先进 J2 行营？"}
NOTES = {
    "145": "师长在 C5。如果 F5 来子吃掉师长，炸弹从 G5 沿铁路就能兑掉它。如果来子从 B5 出发，F5 仍被占住，这条回吃路线就不成立。",
    "142": "对手上一手从 H1 吃到 I1。J2 行营只有一个位置，让 J1 的师长还是 J3 的连长先进？若师长被吃，不能保证马上回吃。",
}


def public(b, first, prefix, m, line, y):
    t = len(prefix)
    if (
        line[:t] != prefix
        or tuple(line[t][1:3]) != m
        or line[t][3] != 0
        or trial.ev.arena.result(b, first, line) != y
    ):
        raise ValueError("invalid continuation")
    return {"moves": line, "score": y}


def packs(folder, source, official, fixtures, sampled):
    trial.setup(folder)
    cases = json.loads(fixtures.read_text())
    items = {}
    for (g, i, b, f, h), row in inputs(source, official, None, ["held", "late"]):
        if (g, i) not in CASES:
            continue
        r = cases[g]
        t = row["at"]
        if (
            b[30:] != r["own"]
            or f != r["first"]
            or h[:t] != r["events"]
            or tuple(h[t][1:3]) != worlds.EXAMPLES[g]
        ):
            raise ValueError("unexpected starting position")
        moves = [tuple(h[t][1:3]), tuple(row["screen"]["move"])]
        lines = [h, h[:t] + row["suffix"]]
        games = [
            public(b, f, h[:t], m, line, y)
            for m, line, y in zip(
                moves, lines, [row["base"], row["score"]], strict=True
            )
        ]
        items[g] = {"own": b[30:], "at": t, "games": games}
    with sampled.open() as file:
        jobs = worlds.jobs(fixtures, 12)
        for pair in map(json.loads, file):
            if len(pair) != 2:
                raise ValueError("missing branch")
            for j, r in enumerate(pair):
                g, n, b, f, h, m = next(jobs)
                pack = items[g]
                if (g, n) != (r["case"], r["draw"]) or pack["games"][j]["moves"][
                    len(h)
                ][1:3] != list(m):
                    raise ValueError("misaligned draw")
                pack["games"].append(public(b, f, h, m, r["moves"], r["score"]))
        if next(jobs, None) is not None or any(
            len(x["games"]) != 26 for x in items.values()
        ):
            raise ValueError("incomplete draws")
    return [items[g] for g, _ in CASES]


def customize(page):
    style = """
    #worlds{display:grid;grid-template-columns:repeat(6,minmax(0,1fr));gap:5px;margin:7px 0}
    #worlds button{padding:5px 0;line-height:1.4;font-size:14px}
    #worlds button:first-child{grid-column:1/-1}
    #worlds button[data-edge="1"]{border-bottom:4px solid #25806c}
    #worlds button[data-edge="-1"]{border-bottom:4px solid #be7042}
    #worlds span{display:block;font-size:12px}
    #totals,#reply{font-size:14px;line-height:1.55;margin:8px 0}
    #reply{color:#205e50;font-weight:650}
    #versions button{font-variant-numeric:tabular-nums}
    @media(min-width:741px){aside{position:sticky;top:6vh;align-self:start}}
    @media(max-width:380px){#worlds{grid-template-columns:repeat(4,minmax(0,1fr))}}
    """
    panel = """<div id="reply" aria-live="polite"></div>
      <strong>保持同一盘面，换一套对手布阵</strong>
      <p id="totals"></p>
      <small>每格左为原着，右为撤离。点格子看两条完整路线。</small>
      <div id="worlds" role="group" aria-label="选择对手布阵"></div>"""
    controls = """
    let world=0;
    const variants=games.map(pack=>pack.games.slice());
    function changeWorld(n) {
      world=n;
      const pack=games[study];
      pack.games=variants[study].slice(2*n,2*n+2);
      update(pack.at);
    }
    function buildGrid(){
      const list=variants[study];
      const holder=$("worlds");
      holder.replaceChildren();
      let better=0,worse=0;
      const result=line=>["负","和","胜"][2*line.score];
      for(let k=0;k<list.length;k+=2){
        const left=list[k],right=list[k+1],idx=k/2;
        const d=Math.sign(right.score-left.score);
        if(idx && d>0) better++;
        if(idx && d<0) worse++;
        const b=document.createElement("button");
        b.dataset.edge=String(d);
        b.textContent=idx ? String(idx).padStart(2,"0") : "原对局";
        const s=document.createElement("span");
        s.textContent=result(left)+" · "+result(right);
        b.append(s);
        b.setAttribute("aria-label",(idx?"模拟布阵 "+idx:"原对局")+"，原着"+result(left)+"，撤离"+result(right));
        b.onclick=()=>changeWorld(idx);
        holder.append(b);
      }
      $("totals").textContent="模拟 12 套，撤离得分更高 "+better+" 套，更低 "+worse+" 套，同分 "+(12-better-worse)+" 套。";
    }
    """
    update = """
      Array.from($("worlds").children).forEach((b,i)=>b.setAttribute("aria-pressed",i===world));
      const next=g.moves[pack.at+1];
      $("reply").textContent=(world?"模拟 "+world:"原对局")+"　"+(next ?
        "对方应手 "+cell(next[1])+" → "+cell(next[2])+"　"+["走空格","吃子","阵亡","同归于尽","夺旗"][next[3]] : "对局结束");
    """
    for a, b in [
        ("</style>", style + "</style>"),
        ('<button id="candidate">备用</button>', ""),
        (
            '    $("candidate").onclick = () => {\n      version = 2;\n      update(games[study].at);\n    };',
            "",
        ),
        ('["original", "camp", "candidate"]', '["original", "camp"]'),
        ("version = 2,", "version = 0,"),
        ("<article>", panel + "<article>"),
        ('$("board").innerHTML = svg;', update + '$("board").innerHTML = svg;'),
        ("    function ask() {", controls + "    function ask() {"),
        (
            '$("quiz").hidden = false;',
            """$("quiz").hidden = false;
      world=0;
      games[study].games=variants[study].slice(0,2);
      buildGrid();""",
        ),
        ('"这盘" + outcome', '"原对局中，" + outcome'),
        ('"改走后得分更高"', '"撤离得分更高"'),
        (
            'button.textContent = ["140 原着", "撤离", "备用"][k];',
            """const [,a,b]=line.moves[pack.at];
        button.textContent=(k?"撤离 ":"原着 ")+cell(a)+"→"+cell(b);""",
        ),
    ]:
        if page.count(a) != 1:
            raise ValueError(f"incompatible replay template {a}")
        page = page.replace(a, b)
    return page


def run(folder, source, official, fixtures, sampled, output):
    items = packs(folder, source, official, fixtures, sampled)
    page = render(
        items,
        studies=[
            (n, 0, title, NOTES[g], f"原对局来自 {g} 组第 {i} 局。")
            for n, ((g, i), title) in enumerate(CASES.items(), 1)
        ],
        title="相同棋谱，换个暗阵呢？",
        number=148,
        labels=("140 原着", "撤离", "备用"),
        footer="机器对局。模拟布阵符合此前公开棋谱和军衔数量，每套均由 140 和带搜索的 061 从分叉续弈，两种走法共用同一套暗阵。12 次抽样只用来观察变化，不能据此估计对人胜率。",
    )
    page = customize(exercise(page, defence=True))
    with output.open("x") as out:
        out.write(page)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("folder", "source", "official", "fixtures", "sampled", "output"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
