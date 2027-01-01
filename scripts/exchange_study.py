"""Same escape squares, opposite results. Export only the AI's private setup."""

import argparse
import json
from pathlib import Path

from junqi.envs.game import private_setup
from scripts import exchange_eval as ev
from scripts import exchange_report as report
from scripts import outlast_study as page

CASES = {
    ("152", 114): (
        "排长在 B1",
        "B3 的暗子至少是排长。硬打最好只能兑掉，实战中排长白送。退入 C2 仍输，沿铁路退到 C1 再转入行营，旅长最终吃到军旗。",
        (0, 0, 1),
        None,
    ),
    ("145", 15): (
        "连长在 B1",
        "打 B2 时，连长也没有吃完活下来的机会。这盘成功兑子，给队友腾出了 B 线。营长后来从 B1 走到 B4，下一手夺旗。两种退法都只得和棋。",
        (1, 0.5, 0.5),
        "route",
    ),
}

DIALOG = """
    const choices=["firstMove","secondMove","thirdMove"];
    function ask() {
      stop();
      version=0;
      $("quiz").hidden=false;
      $("review").hidden=true;
      const p=games[study];
      $("question").textContent="第 "+(p.at+1)+" 手，从 B1 出发，怎么走？";
      choices.forEach((id,i)=>{
        const [,a,b]=p.games[i].moves[p.at];
        $(id).textContent=cell(a)+" → "+cell(b);
        $(id).onclick=()=>reveal(i);
      });
      update(p.at);
    }
    function reveal(i) {
      const p=games[study], chosen=p.pick;
      $("quiz").hidden=true;
      $("review").hidden=false;
      version=i ?? chosen;
      const mine=i==null ? "" : "你选了 "+$(choices[i]).textContent+"。";
      $("answer").textContent=mine+"153 选了 "+$(choices[chosen]).textContent+"。可切换三条路线看完整对局。";
      $("other").textContent=study ? "再试第一局" : "试试第二局";
      update(p.at);
    }
    $("skip").onclick=()=>reveal();
    $("fight").onclick=()=>{
      const h=games[study].games[version].moves;
      const t=h.findIndex((e,i)=>i>=at && e[3]);
      update(t<0 ? h.length : t+1);
    };
    $("other").onclick=()=>{
      study=1-study;
      $("example").selectedIndex=study;
      ask();
    };
    ask();
"""


def quiz(html):
    src = page.exercise(html)
    start = src.index("    function ask()")
    end = src.index("</script>", start)
    src = src[:start] + DIALOG + src[end:]
    for a, b in (
        (
            '<button id="secondMove"></button>',
            '<button id="secondMove"></button><button id="thirdMove"></button>',
        ),
        (
            "<article>",
            '<div class="row"><button id="fight">跳到下一次交战</button><button id="other"></button></div><article>',
        ),
        (
            '$("board").innerHTML = svg;',
            """$("board").innerHTML = svg;
        $("fight").disabled=done;
        $("fight").textContent=g.moves.some((e,k)=>k>=at&&e[3]) ? "下一次交战" : "后续无交战，看终局";""",
        ),
    ):
        if src.count(a) != 1:
            raise ValueError("changed replay template")
        src = src.replace(a, b)
    return src


def pack(g, x, y):
    group, n = g["group"], g["game"]
    _, _, scores, risk = CASES[group, n]
    b, f, h, t = g["board"], g["first"], g["events"], x["at"]
    report.verify(g, x, False)
    if y["at"] != t or report.verify(g, y, True) != risk:
        raise ValueError("different choice")
    lines = [h, h[:t] + x["suffix"], h[:t] + y["suffix"]]
    if (g["score"], x["score"], y["score"]) != scores or [u[t][1:3] for u in lines] != [
        [5, 7 if n == 114 else 6],
        [5, 11],
        [5, 10],
    ]:
        raise ValueError("wrong lesson")
    return {
        "own": private_setup(b, 0)[30:],
        "at": t,
        "pick": 0 if risk else 2,
        "games": [page.arm(b, f, u, z) for u, z in zip(lines, scores, strict=True)],
    }


def run(paths, short, reach, output):
    ev.ev.web.setup()
    packs = {}
    with short.open() as a, reach.open() as b:
        for g, x, y in zip(
            ev.source(paths, False), map(json.loads, a), map(json.loads, b), strict=True
        ):
            key = g["group"], g["game"]
            if key in CASES:
                packs[key] = pack(g, x, y)
    notes = [
        (k, 0, name, text, f"{group} 组第 {n} 局 · 同一开局，对手自行应对。")
        for k, ((group, n), (name, text, *_)) in enumerate(CASES.items(), 1)
    ]
    html = page.render(
        [packs[k] for k in CASES],
        studies=notes,
        title="从 B1 出发，打还是退？",
        number=153,
        labels=("进攻", "进行营", "走铁路"),
        footer="离线机器对局，每盘只展示我方视角。153 先保留长距离出路，若撤退会暴露队友或耽误队友夺旗，则保留进攻。",
    )
    with output.open("x") as out:
        out.write(quiz(html))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("output", "short", "reach"):
        p.add_argument(k, type=Path)
    p.add_argument("paths", type=Path, nargs="+")
    run(**vars(p.parse_args()))
