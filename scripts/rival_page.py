"""Compare every intervention from the observer's side, including setbacks."""

import argparse
from pathlib import Path

from junqi.envs.game import private_setup, reconstruct
from scripts import rival_eval as trial
from scripts.assault_study import render
from scripts.entry_study import exercise
from scripts.rival_follow import captures, cases

ev = trial.ev


def cell(i):
    return chr(65 + i // 5) + str(i % 5 + 1)


def arm(v, b, f, h, t, y):
    if ev.arena.result(b, f, h) != y:
        raise ValueError("invalid continuation")
    m = tuple(h[t][1:3])
    board, actions, p = trial.guard.distribution(ev.web.player.actor, trial.model, v, m)
    prob = p.sum(1)
    top = [
        [*actions[i], round(float(prob[i]) * 100, 1)]
        for i in prob.argsort(descending=True)[:3].tolist()
    ]
    risk = sum(
        float(p[n, board[j] :].sum())
        for n, (_, j) in enumerate(actions)
        if 7 <= board[j] <= 9
    )
    book = captures(v, m)
    note = ""
    if len(h) > t + 1:
        reply = tuple(h[t + 1][1:4])
        if reply in book:
            if len(h) > t + 2 and h[t + 2][2] == reply[1] and h[t + 2][3] in (1, 3):
                note = "我方随即在同一格吃回或兑掉了来子。"
            elif book[reply]:
                note = "我方有把握在同一格吃回或兑掉来子，这盘没有这样走。"
            else:
                note = "按当时可见的棋谱，不能保证马上吃回或兑掉来子。"
    return {
        "moves": h,
        "score": y,
        "risk": round(100 * risk, 1),
        "top": top,
        "note": note,
    }


def pack(r, row):
    t = row["at"]
    b, f, h = r["board"], r["first"], r["events"]
    own = private_setup(b, 0)
    v = reconstruct(own, 0, f, h[:t])
    old = tuple(h[t][1:3])
    q = trial.guard.propose(ev.web.player.actor, trial.model, v, old)
    if (
        not q
        or list(q.move) != row["suffix"][0][1:3]
        or q.target != row["screen"]["target"]
    ):
        raise ValueError("different prediction")
    games = [
        arm(v, b, f, h, t, r["score"]),
        arm(v, b, f, h[:t] + row["suffix"], t, row["score"]),
    ]
    name = ("师长", "军长", "司令")[v.board[q.move[0]] - 7]
    title = f"{r['group']} 组 · 第 {r['game']} 局"
    note = f"原着走完，模型估计 {cell(q.target)} 的{name}下一手遇到更大军官或炸弹的概率为 {q.before:.1%}。改走把它调到 {cell(q.move[1])}。"
    if (r["group"], r["game"]) == ("145", 19):
        note += "原着把炸弹送到 G5。对手从 F5 吃进 C5 时，整条铁路就让了出来。"
    return (title, note, ""), {"own": own[30:], "at": t, "games": games}


def interactive(page):
    css = """
    #forecast {margin:12px 0; font-size:14px}
    #forecast .stat {display:grid;align-items:center;grid-template-columns:5em 1fr 4em;gap:8px}
    #forecast .stat:last-of-type {margin-bottom:6px}
    .track {background:#d9ded3;border-radius:6px;overflow:hidden}
    .track i {display:block;height:8px;background:#bd692b}
    #bar1 {background:#256a5a}
    #predicted,#actual {font-size:14px;margin:4px 0}
    #actual {color:#1e6554;font-weight:650}
    @media(min-width:761px){aside{position:sticky;top:4vh;align-self:start}}
    """
    panel = """<div id="forecast">
      <strong>分叉后第一手 · 我方任一大子遇险概率</strong>
      <div class="stat"><span>140 原着</span><span class="track"><i id="bar0"></i></span><b id="p0"></b></div>
      <div class="stat"><span>预警改走</span><span class="track"><i id="bar1"></i></span><b id="p1"></b></div>
      <div id="predicted"></div><div id="actual"></div>
    </div>"""
    update = """
      pack.games.forEach((line,idx)=>{
        $("bar"+idx).style.width=line.risk+"%";
        $("p"+idx).textContent=line.risk.toFixed(1)+"%";
      });
      const moveName=(a,b)=>cell(a)+"→"+cell(b);
      $("predicted").textContent="预测应手　"+g.top.map(([a,b,p])=>moveName(a,b)+" "+p+"%").join("　");
      const answer=g.moves[pack.at+1];
      $("actual").textContent=answer ?
        "实际应手　"+moveName(answer[1],answer[2])+"　"+["走空格","吃子","阵亡","同归于尽","夺旗"][answer[3]]+"。"+g.note :
        "对局已结束，没有下一手。";
    """
    for a, b in [
        ("</style>", css + "</style>"),
        ('<button id="candidate">备用</button>', ""),
        (
            '    $("candidate").onclick = () => {\n      version = 2;\n      update(games[study].at);\n    };',
            "",
        ),
        ('["original", "camp", "candidate"]', '["original", "camp"]'),
        ("version = 2,", "version = 1,"),
        ("<article>", panel + "<article>"),
        ('$("board").innerHTML = svg;', update + '$("board").innerHTML = svg;'),
    ]:
        if page.count(a) != 1:
            raise ValueError(f"incompatible template {a}")
        page = page.replace(a, b)
    return page


def run(folder, output, record):
    trial.setup(folder)
    items = {}
    for source, report, parts in record:
        for r, row in cases(Path(source), Path(report), parts.split(",")):
            key = r["group"], r["game"]
            if key in items:
                raise ValueError("duplicate study")
            items[key] = pack(r, row)
    featured = [("145", 19), ("142", 80)]
    keys = [k for k in featured if k in items] + [k for k in items if k not in featured]
    if not keys:
        raise ValueError("empty study")
    page = render(
        [items[k][1] for k in keys],
        studies=[(i, 0, *items[k][0]) for i, k in enumerate(keys, 1)],
        title="大子遇险，撤还是接应？",
        number=147,
        labels=("140 原着", "预警改走", "备用"),
        footer="与带搜索的 061 的机器对局，所选批次的改走局面全部列出。遇险指师长、军长或司令在对手下一手被更大的军官吃掉或被炸。同级互兑不计，回吃另看。预测只用己方和当时公开棋谱，百分比四舍五入。两条线各续弈一次，结果只代表这盘。",
    )
    page = interactive(exercise(page, defence=True))
    for i in range(1, len(keys) + 1):
        page = page.replace(f"第 {i} 组 · ", f"第 {i} 例 · ")
    with output.open("x") as f:
        f.write(page)
    print(len(keys), "studies")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--record", action="append", nargs=3, required=True)
    run(**vars(p.parse_args()))
