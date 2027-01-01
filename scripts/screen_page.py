"""Interactive comparison over the complete public continuations from game 86."""

import argparse
import json
from pathlib import Path

from junqi.envs.game import private_setup, reconstruct, rotate
from scripts import screen_study as study
from scripts.assault_study import render
from scripts.entry_study import exercise

OPTIONS = ((41, 36), (41, 46), (41, 40), (41, 42))


def pack(source, answers):
    study.ev.web.setup()
    b, f, h, old, new = study.position(source)
    if (old, new) != OPTIONS[:2]:
        raise ValueError("wrong pair")
    own = private_setup(b, 0)
    v = reconstruct(own, 0, f, h)
    if {m for m in v.actions if v.board[m[0]] == 10} != set(OPTIONS):
        raise ValueError("missing bomb moves")
    tables = {m: {} for m in OPTIONS}
    with answers.open() as file:
        for r in map(json.loads, file):
            m = tuple(r["move"])
            a = tuple(r["reply"]) if r["reply"] is not None else None
            p = study.after(b, f, h, m)
            line = p + r["tail"]
            if (
                a in tables[m]
                or (a and tuple(line[28][1:3]) != a)
                or study.ev.arena.result(b, f, line) != r["score"]
            ):
                raise ValueError("invalid or repeated continuation")
            tables[m][a] = {"moves": line, "score": r["score"]}
    games = [t.pop(None) for t in tables.values()]
    for j, (m, t) in enumerate(tables.items()):
        p = study.after(b, f, h, m)
        opp = reconstruct(private_setup(b, 1), 1, f, p)
        legal = {rotate(x, 1) for x in opp.actions} if j < 2 else set()
        if legal != t.keys() or (legal and games[j] not in t.values()):
            raise ValueError("wrong set of opponent responses")
        games.extend(t[a] for a in sorted(t))
    if [g["score"] for g in games[:4]] != [0, 1, 0, 0] or any(
        g["moves"][28][1:3] != [50, 51] for g in games[:2]
    ):
        raise ValueError("example no longer matches the explanation")
    return {"own": own[30:], "at": 27, "games": games}


def interactive(page):
    controls = """<label for="reply">换对手第 29 手</label>
      <select id="reply"></select>
      <div id="compare" aria-live="polite"></div>"""
    extra = """
    const lines = games[0].games;
    const defaults = lines.slice(0,4);
    const arms = [new Map(),new Map()];
    for (const line of lines.slice(4)) {
      const [,a,b]=line.moves[28];
      const side = line.moves[27][2]===36 ? 0 : 1;
      arms[side].set(cell(a)+" → "+cell(b),line);
    }
    const select=$("reply");
    select.add(new Option("按电脑原来的应手",""));
    for (const name of [...new Set(arms.flatMap(m=>[...m.keys()]))].sort()) {
      const tag=arms.every(m=>m.has(name))?"":(arms[0].has(name)?" · 仅 H2":" · 仅 J2");
      select.add(new Option(name+tag,name));
    }
    function choose(i,key) {
      if (i>1) key="";
      if (key && !arms[i].has(key)) i=1-i;
      for (let j=0;j<2;j++) lines[j]=arms[j].get(key) || defaults[j];
      version=i;
      select.value=key;
      update(key ? 29 : 27);
    }
    select.onchange=()=>choose(version,select.value);
    ["original","camp","candidate","middle"].forEach((id,i)=>{
      $(id).onclick=()=>choose(i,select.value);
    });
    """
    status = """
      const key=select.value;
      select.disabled=version>1;
      $("compare").textContent=version>1 ? "I1 和 I3 只展示电脑原来的应手。选择 H2 或 J2 可换应手。" :
        key ? "对手走 "+key+"。"+(arms.every(m=>m.has(key)) ?
          "切换 H2 和 J2，比较相同应手下的结果。" :
          "另一个落点下这手不合法，仅展示可走的一侧。") :
          "无论炸弹去 H2 还是 J2，电脑都走 K1 → K2。可从上方另选一手。";
    """
    changes = [
        ("改走后得分更高", "J2 胜，H2 负"),
        (
            '<label for="example">选择对局</label>',
            "<label>145 批第 86 局 · 第 28 手前，K1 已确定是敌军长</label>",
        ),
        ('<select id="example">', '<select id="example" hidden>'),
        (
            '<div aria-live="polite" id="readout">',
            controls + '<div aria-live="polite" id="readout">',
        ),
        (
            '<button id="candidate">I1</button>',
            '<button id="candidate">I1</button><button id="middle">I3</button>',
        ),
        (
            '["original", "camp", "candidate"]',
            '["original", "camp", "candidate", "middle"]',
        ),
        ('["H2 原着", "J2 拦截", "I1"]', '["H2 原着", "J2 拦截", "I1", "I3"]'),
        (
            'button.setAttribute("aria-pressed", k === version);',
            'button.disabled = Boolean(key && k<2 && !arms[k].has(key));\n        button.setAttribute("aria-pressed", k === version);',
        ),
        (
            'sub.textContent = ["负", "和", "胜"]',
            'sub.textContent = button.disabled ? "此应手不合法" : ["负", "和", "胜"]',
        ),
        ('"这盘" + outcome + "。"', '"对手走 K1 → K2 时，" + outcome + "。"'),
        ('$("board").innerHTML = svg;', status + '$("board").innerHTML = svg;'),
        ("    ask();\n    </script>", extra + "    ask();\n    </script>"),
        (
            "</style>",
            """#compare {font-size:14px;line-height:1.55;color:#694413;margin:6px 0}
      #versions {display:grid;grid-template-columns:1fr 1fr;margin:8px 0}
      #reply {margin-top:4px} #example[hidden] {display:none}
      </style>""",
        ),
    ]
    for a, b in changes:
        if page.count(a) != 1:
            raise ValueError(f"incompatible template {a}")
        page = page.replace(a, b)
    return page


def run(source, answers, output):
    page = render(
        [pack(source, answers)],
        studies=[
            (
                1,
                0,
                "炸弹进哪座行营？",
                "原着把炸弹从 I2 调去 H2。敌军长从 K1 连吃 K2、K4，再夺 L4。改走 J2，就能在它吃进 K2 时兑掉它。",
                "对手若不走 K2，还能赢吗？换一种应手，比较两个落点。",
            )
        ],
        title="炸弹赶得上吗？",
        number=146,
        labels=("H2 原着", "J2 拦截", "I1"),
        footer="机器续弈，双方都有搜索。H2 和 J2 列出这盘实际棋阵的全部合法应手，I1 和 I3 只走原应手。应手数量不能当成实战概率。",
    )
    with output.open("x") as out:
        out.write(interactive(exercise(page, defence=True)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("source", "answers", "output"):
        p.add_argument(name, type=Path)
    run(**vars(p.parse_args()))
