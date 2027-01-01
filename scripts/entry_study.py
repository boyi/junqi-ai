"""Review the same gate from the attacking player's perspective."""

import argparse
import json
from itertools import chain
from pathlib import Path

from junqi.envs.game import private_setup
from junqi.models.entry_value import load
from scripts import active_eval as ev
from scripts.assault_study import render

NOTES = {
    (
        "138",
        63,
    ): "工兵排雷后被 C2 的棋吃掉。第 51 手，营长从 D3 进 C2，随后攻入 B2，第 55 手夺旗。原局下到第 346 手成和。",
    (
        "142",
        41,
    ): "原局工兵先上 B1，再从 A1 夺旗。若对方第 76 手用 C2 的工兵吃 B1，双方兑掉，另一次续弈反而在第 96 手输棋。",
    (
        "138",
        23,
    ): "模型担心工兵被回吃。这次确实被兑掉了，但连长接着从 C2 进 B2。第 59 手，我方从 B2 夺旗。",
    (
        "141b",
        35,
    ): "两条线都排掉了 B2 的地雷，也都被 B3 回吃。原局先占 J4 行营，对方走到 J5。提前进攻后，对方第 24 手进了 J4。",
    (
        "136",
        47,
    ): "我方把 B4 当成可能的地雷，提前出击的工兵直接阵亡。后来仍然夺旗，不能把胜局全归功于排雷。",
}


def records(path):
    with path.open() as f:
        yield from map(json.loads, f)


def pack(net, job, row):
    g, i, r, archive = job
    key = (g, i)
    b = r["board"]
    t = row["at"]
    h, y = ev.baseline(r, archive)
    line = h[:t] + row["suffix"]
    if (
        h[t:] != row["control"]
        or row["base"] != y
        or ev.arena.result(b, r["first"], line) != row["score"]
        or h[t][1:3] != row["offer"]["wait"]
        or line[t][1:3] != row["offer"]["attack"]
        or not g.isalnum()
    ):
        raise ValueError("incorrect public comparison")
    est = net.forecast(row["x"])
    arms = [{"moves": h, "score": y}, {"moves": line, "score": row["score"]}]
    choose = int(est.gap > 0)
    name = f"{g} 批第 {i} 局 · 第 {t + 1} 手"
    selection = ("保留原着", "立即进攻")[choose]
    note = (
        f"联合模型建议{selection}。它估计立即进攻得 {est.attack:.3f} 分，"
        f"原着得 {est.wait:.3f} 分，工兵成功排雷且随即被吃或兑掉的概率为 {est.lost:.0%}。"
    )
    explanation = NOTES.get(key)
    if not explanation:
        if line[t][3] != 1:
            explanation = (
                "工兵没有成功排雷。对照两条路线，观察这次出击给对方留下了什么机会。"
            )
        elif row["direct"][2]:
            explanation = "工兵排雷后立刻被回吃。接下来，看看哪枚棋还能接应。"
        else:
            explanation = "工兵成功排雷，下一手也没有被吃掉。观察对方能否阻止攻旗。"
    priority = list(NOTES).index(key) if key in NOTES else 10 + (y == row["score"])
    game = {"at": t, "own": private_setup(b, 0)[30:], "games": [*arms, arms[choose]]}
    return priority, (name, note, explanation), game


def exercise(page, *, defence=False):
    """Keep moves, scores and estimates out of the question until a local choice."""
    panel = """<div id="quiz">
        <strong id="question"></strong>
        <div class="row"><button id="firstMove"></button><button id="secondMove"></button></div>
        <div class="row"><button id="skip">直接看复盘</button></div>
        <small>金色为我方，青色为对方。请选择你看好的下一手。选择仅用于本页展示，不会上传。</small>
      </div>
      <div id="review" hidden>
      <strong id="answer" aria-live="polite"></strong>
      """
    dialog = """
    function ask() {
      stop();
      $("quiz").hidden = false;
      $("review").hidden = true;
      const pack = games[study];
      $("question").textContent = "第 " + (pack.at+1) + " 手，你会怎么走？";
      ["firstMove","secondMove"].forEach((id,i)=>{
        const [,a,b] = pack.games[i].moves[pack.at];
        $(id).textContent = cell(a) + " → " + cell(b);
      });
      update(pack.at);
    }
    function reveal(i) {
      const pack = games[study];
      $("quiz").hidden = true;
      $("review").hidden = false;
      version = i;
      const diff = pack.games[1].score - pack.games[0].score;
      const outcome = diff === 0 ? "两条路线同分" : diff > 0 ? "立即进攻得分更高" : "原着得分更高";
      $("answer").textContent = (i===2 ? "" : "你选了 " + $(i ? "secondMove" : "firstMove").textContent + "。") + "这盘" + outcome + "。";
      update(pack.at);
    }
    $("firstMove").onclick = ()=>reveal(0);
    $("secondMove").onclick = ()=>reveal(1);
    $("skip").onclick = ()=>reveal(2);
    ask();
    """
    if defence:
        dialog = dialog.replace("立即进攻得分更高", "改走后得分更高").replace(
            "version = i;", "version = i===2 ? 1 : i;"
        )
    changes = [
        ('<div class="row" id="versions"', panel + '<div class="row" id="versions"'),
        (
            "</footer>",
            (
                '</footer><p><a href="http://51.79.229.74:8080/junqi/duel-140.html" '
                'target="_blank" rel="noopener noreferrer" style="color:#18594d">'
                "与线上 140 换边下两局 ↗</a>　<small>每局可自愿参加评估</small></p></div>"
            ),
        ),
        ("m = fork ? g.moves[at]", 'm = !$("quiz").hidden ? null : fork ? g.moves[at]'),
        (
            "study = e.target.selectedIndex;\n      update(games[study].at);",
            "study = e.target.selectedIndex;\n      ask();",
        ),
        ('if (["SELECT", "INPUT"]', 'if (!$("quiz").hidden || ["SELECT", "INPUT"]'),
        ("    draw();\n  </script>", dialog + "</script>"),
    ]
    for old, new in changes:
        if page.count(old) != 1:
            raise ValueError("incompatible replay template")
        page = page.replace(old, new)
    return page


def run(folder, output, archive, runs, source):
    ev.web.setup()
    net = load(folder / "joint.pt")
    items = []
    rows = chain.from_iterable(records(path) for path in source)
    for job, row in zip(ev.data.jobs(archive, runs), rows, strict=True):
        if job[:2] != (row["group"], row["game"]):
            raise ValueError("different game")
        if "at" in row:
            items.append(pack(net, job, row))
    if not items:
        raise ValueError("empty study")
    items.sort(key=lambda x: x[0])
    page = render(
        [x[2] for x in items],
        studies=[(i, 0, *x[1]) for i, x in enumerate(items, 1)],
        title="工兵现在出手吗？",
        number=143,
        labels=("140 原着", "立即进攻", "联合模型"),
        footer="离线机器对局，对手使用带搜索的 061。仅列入通过安全检查的分叉。联合模型从前两条路线中选一条。分数按胜一分、和半分、负零分计算。预测来自快速棋训练，在搜索对局中可能失准。结果只适用于这次续弈。",
    )
    with output.open("x") as f:
        f.write(exercise(page))
    print(len(items), "pairs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--archive", nargs=3, action="append", default=[])
    parser.add_argument("--runs", nargs=2, action="append", default=[])
    parser.add_argument("--source", type=Path, nargs="+", required=True)
    run(**vars(parser.parse_args()))
