"""Interactive one-position study with every legal reply at the second fork."""

import argparse
import json
from pathlib import Path

from junqi.envs.game import private_setup, reconstruct, rotate
from scripts import branch_rail as rail
from scripts.assault_study import render
from scripts.entry_study import exercise


def study(b, first, h, row, replies):
    own = private_setup(b, 0)
    attack = h + row["suffix"][:1]
    defend = reconstruct(private_setup(b, 1), 1, first, attack)
    legal = {rotate(m, 1) for m in defend.actions}
    if len(legal) != len(replies) or legal != {tuple(r["reply"]) for r in replies}:
        raise ValueError("incomplete response set")

    def game(line, score):
        if rail.ev.arena.result(b, first, line) != score:
            raise ValueError("invalid game")
        return {"moves": line, "score": score}

    games = [
        game(h + row["control"], row["base"]),
        game(h + row["suffix"], row["score"]),
    ]
    answers = sorted(replies, key=lambda r: (r["reply"] != [26, 29], r["reply"]))
    for r in answers:
        line = attack + r["suffix"]
        prefix = line[: len(attack) + 1]
        v = reconstruct(own, 0, first, prefix)
        if (
            prefix[-1][1:3] != r["reply"]
            or r["open"] != (rail.ENGINEER in v.actions)
            or r["played"] != (tuple(line[len(prefix)][1:3]) == rail.ENGINEER)
        ):
            raise ValueError("incorrect railway annotation")
        games.append(game(line, r["score"]))
    if games[1] not in games[2:]:
        raise ValueError("missing original game")
    return {"own": own[30:], "at": len(h), "games": games}, [r["open"] for r in answers]


def interactive(page, access):
    panel = """<label for="reply">换对手第 38 手 · 全部 33 种应手</label>
        <select id="reply"></select>
        <div id="access" aria-live="polite"></div>"""
    dialog = """
    const variants = games[0].games.slice(2);
    const routes = ROUTES;
    const namesOfResults = ["负","和","胜"];
    const option = (line, i) => {
      const [,a,b] = line.moves[37];
      const tag = i===0 ? " · 新防守" : (a===25 && b===30 ? " · 原应手" : "");
      return new Option(cell(a)+" → "+cell(b)+tag, i);
    };
    variants.forEach((line,i)=>$("reply").add(option(line,i)));
    function reroute() {
      version = 2;
      games[0].games[2] = variants[+$("reply").value];
      update(38);
    }
    $("reply").onchange = reroute;
    $("candidate").onclick = reroute;
    """.replace("ROUTES", json.dumps(access))
    detail = """
      if (version===2) {
        const free = routes[+$("reply").value];
        $("access").textContent = (free ? "工兵下一手仍可从 G3 到 B2。" : "铁路被堵，工兵下一手到不了 B2。")+
          "这条续弈我方"+ namesOfResults[2*g.score]+"。";
      } else {
        $("access").textContent = "选一种应手，看看工兵还能否从 G3 赶到 B2。";
      }
    """
    changes = [
        (
            '<label for="example">选择对局</label>',
            "<label>138 批第 99 局 · 军旗已亮，B2 身份未知</label>",
        ),
        ('<select id="example">', '<select id="example" hidden>'),
        (
            '<div aria-live="polite" id="readout">',
            panel + '<div aria-live="polite" id="readout">',
        ),
        ('$("board").innerHTML = svg;', detail + '$("board").innerHTML = svg;'),
        ("    ask();\n    </script>", dialog + "    ask();\n    </script>"),
        ('"这盘" + outcome + "。"', '"按原应手，" + outcome + "。"'),
        (
            "</style>",
            """#access {font-size:14px;color:#80521d;margin:4px 0}
        #reply {margin-top:4px} #example[hidden] {display:none}
        </style>""",
        ),
    ]
    for marker, new in changes:
        if page.count(marker) != 1:
            raise ValueError(f"unexpected page template {marker}")
        page = page.replace(marker, new)
    return page


def run(raw, archive, source, answers, output):
    with answers.open() as f:
        pack, access = study(
            *rail.position(raw, archive, source), list(map(json.loads, f))
        )
    page = render(
        [pack],
        studies=[
            (
                1,
                0,
                "军长让路",
                "第 37 手军长从 B4 进 B2 后阵亡。若对方像原局那样走 F1 → G1，工兵便能经右侧铁路绕到 B2。",
                "试试 F2 → F5。防守方不知道 G3 是工兵，仍可先堵铁路，争取一手。",
            )
        ],
        title="军长该不该冒险？",
        number=145,
        labels=("140 原着", "军长进攻", "换应手"),
        footer="离线机器对局。对手为带搜索的 061。选择后展示这盘实际棋阵的全部合法应手，每条都由机器续弈到底。应手的数量不能当作胜率。",
    )
    with output.open("x") as f:
        f.write(interactive(exercise(page, defence=True), access))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("raw")
    p.add_argument("archive")
    for name in ("source", "answers", "output"):
        p.add_argument(name, type=Path)
    run(**vars(p.parse_args()))
