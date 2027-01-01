"""A second decision after seeing a real response from a searched computer opponent."""

import argparse
import json
from pathlib import Path

from junqi.envs.game import Memory, private_setup
from scripts import active_eval as ev
from scripts.assault_study import render
from scripts.entry_study import exercise

EXAMPLES = {
    (
        "138",
        5,
    ): "原局的连长经 B3、C4、B5 进入 B4。两次互兑后，对手先无棋可走。改走 B2 再退回 C2，给了对手直下 K1 的机会。",
    (
        "139b",
        63,
    ): "旅长抢到 B5，下一手进 B4 吃子，家里却没守住。缓一步先落 C5，两种续着都走到了和棋。",
    (
        "139",
        38,
    ): "第 104 手从 D3 进 C3，最终丢旗。先去 E2，再去 F3，守到和棋。两条线都暂时有两枚能走的棋。",
    (
        "138b",
        29,
    ): "原局营长直上 B1 被吃，靠余下的排长守和。若先下 K1 再进 G1，暂时能保留两枚棋，但营长随后重返 B1 又被吃掉。",
    (
        "139b",
        3,
    ): "同样先占 E2 行营，对手沿铁路到 K5。接下来走 D1 守和，走 D3 落败。保住两枚棋并不能保证守和。",
    (
        "139",
        37,
    ): "对手从 J4 逼近军旗。退回 J2 避开了 K3 的直接损失，随后反攻 K2 失败，三条路线都没能守住旗。",
}


def arm(b, first, line, y):
    if ev.arena.result(b, first, line) != y:
        raise ValueError("wrong score")
    own = private_setup(b, 0)
    m = Memory(own, 0, first)
    active = []
    for e in line:
        active.append(None if e[0] else len({i for i, _ in m.decision().actions}))
        m.push(e)
    return {"moves": line, "score": y, "active": active}


def pack(game, rec, one):
    g = game["group"]
    b, f, h = game["board"], game["first"], game["events"]
    t = rec["at"]
    if (
        not g.isalnum()
        or one["cut"] != t + 2
        or one["at"] != t
        or one["base"] != rec["base"]
        or rec["base"] != game["score"]
        or one["full"] != rec["score"]
        or one["suffix"][:2] != rec["suffix"][:2]
        or one["suffix"][2] == rec["suffix"][2]
        or h[t] == rec["suffix"][0]
        or h[t][0]
        or rec["suffix"][2][0]
    ):
        raise ValueError("not a two-stage comparison")
    lines = [
        arm(b, f, h, game["score"]),
        arm(b, f, h[:t] + one["suffix"], one["first"]),
        arm(b, f, h[:t] + rec["suffix"], rec["score"]),
    ]
    return {"at": t, "own": private_setup(b, 0)[30:], "games": lines}


QUIZ = """
    let initial = "";
    function nameOf(move) { return cell(move[1]) + " → " + cell(move[2]); }
    function ask(step = 0) {
      stop();
      const pack = games[study], fork = pack.at + 2 * step;
      const line = pack.games[2].moves;
      $("quiz").hidden = false;
      $("review").hidden = true;
      version = 2;
      $("question").textContent = step
        ? "第 2 问　假设先走 " + nameOf(line[pack.at]) + "，对手走了 " +
          nameOf(line[pack.at+1]) + "。现在怎么走？"
        : "第 1 问　第 " + (fork+1) + " 手，只剩两枚可动棋子。你选哪手？";
      ["firstMove", "secondMove"].forEach((id,i)=>{
        const k = step + ((i + study + step) % 2);
        const m = pack.games[k].moves[fork];
        $(id).textContent = nameOf(m);
        $(id).onclick = () => {
          if (!step) { initial = nameOf(m); ask(1); }
          else { reveal(k, nameOf(m)); }
        };
      });
      update(fork);
    }
    function reveal(k, second) {
      $("quiz").hidden = true;
      $("review").hidden = false;
      version = k;
      const t = games[study].at;
      $("answer").textContent = second
        ? "第一问 " + initial + "。第二问 " + second + "。可切换三条路线对照终局。"
        : "比较原着、只改第一手、改后再连续防守。";
      update(t + (second ? 2 : 0));
    }
    $("skip").onclick = () => reveal(2);
    $("repeat").onclick = () => ask();
    $("again").onclick = () => { if (!version) version = 2; update(games[study].at+2); };
    ask();
"""


def run(source, pairs, once, output):
    cases = {}
    with source.open() as a, pairs.open() as b, once.open() as c:
        for r, q, z in zip(*(map(json.loads, f) for f in (a, b, c)), strict=True):
            key = (r["group"], r["game"])
            if key != (q["group"], q["game"]) or key != (z["group"], z["game"]):
                raise ValueError("mixed records")
            if key in EXAMPLES:
                if key in cases:
                    raise ValueError("duplicate case")
                cases[key] = pack(r, q, z)
    names = [
        (
            n,
            0,
            f"{g} 组第 {i} 局",
            note,
            "第二问固定从改走后的局面开始，便于比较两种续着。",
        )
        for n, ((g, i), note) in enumerate(EXAMPLES.items(), 1)
    ]
    page = exercise(
        render(
            [cases[k] for k in EXAMPLES],
            studies=names,
            title="只剩两枚活子，怎么留退路？",
            number=149,
            labels=("140 原着", "只改一手", "连续防守"),
            footer="机器对局，对手为带搜索的 061。题目取自训练阵，选择只留在本页，不计入真人对战。",
        ),
        defence=True,
    )
    start = page.index("    function ask()")
    end = page.index("</script>", start)
    page = page[:start] + QUIZ + page[end:]
    for old, new in [
        (
            'let caption = "初始布阵";',
            'let caption = $("quiz").hidden ? "初始布阵" : "第 " + (at+1) + " 手待选";',
        ),
        (
            "fork = at === pack.at,",
            "fork = at === pack.at || (version > 0 && at === pack.at + 2),",
        ),
        (
            '<strong id="answer"',
            '<div class="row"><button id="again">跳到第二问</button><button id="repeat">重新答题</button></div><strong id="answer"',
        ),
        (
            '$("readout").textContent = caption;',
            '$("readout").textContent = (g.active[at] == null ? "" : "可动 " + g.active[at] + " 枚　") + caption;',
        ),
    ]:
        if page.count(old) != 1:
            raise ValueError("template changed")
        page = page.replace(old, new)
    with output.open("x") as out:
        out.write(page)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("source", "pairs", "once", "output"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
