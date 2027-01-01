"""Show every intervention from the friendly side, including unchanged results."""

import argparse
import json
from pathlib import Path

from junqi.envs.game import PIECES, private_setup
from scripts import active_eval as ev
from scripts.assault_study import render
from scripts.intercept_study import square

NOTES = {
    (
        "139",
        114,
    ): "第 90 手，两条试验线都抢到 B1。只改一手时，旅长从 I1 上去，留下军长进攻。连续防守派军长上去，旅长又回到 J2。前者赢棋，后者和棋。",
    (
        "141",
        118,
    ): "原局第 153 手丢旗。改走后，司令还是回到了 B3，排长在 B5 被吃，但我方先一步从 B4 夺旗。",
    (
        "138",
        110,
    ): "排长先从 L5 出动，连长晚两手才到 D1。对方已抢到 B1，第 89 手吃掉连长。原局两枚棋都活过了这轮。",
    (
        "139",
        33,
    ): "第 53 手排长仍然去了 B1。到第 55 手三枚棋还能动，但工兵随即兑掉，连长也被吃。对方在第 60 手吃掉了最后的排长。",
    (
        "139",
        46,
    ): "看原局第 107 手。军长在 B5 和对方兑掉，连长随后经 G5 反攻。改走后军长进了行营，G2 的连长却马上被吃。",
    (
        "139",
        88,
    ): "原局团长进了 C4 行营。改走后军长来到 E1，团长在第 161 手被 I5 的暗子吃掉。之后只改一手的路线仍能下和，连续防守却输了。",
    (
        "138",
        39,
    ): "只改一手时，工兵从 K3 直吃 B4，马上被回吃。连续防守时，工兵先到 B5，等对方离开 B1 再吃 B4，第 159 手夺旗。",
}


def pack(job, rec, alt):
    g, i, r, row = job
    key = (g, i)
    t = rec["at"]
    h, y = ev.baseline(r, row)
    if (
        (alt["group"], alt["game"], alt["at"]) != (*key, t)
        or y != rec["base"]
        or h[t][1:3] != rec["old"]
        or rec["suffix"][0][1:3] != rec["move"]
        or alt["suffix"][:2] != rec["suffix"][:2]
    ):
        raise ValueError("mismatched branches")
    own = private_setup(r["board"], 0)
    v = ev.observe(own, r["first"], h[:t])
    games = [{"moves": h, "score": y}]
    for arm in (alt, rec):
        line = h[:t] + arm["suffix"]
        if ev.arena.result(r["board"], r["first"], line) != arm["score"]:
            raise ValueError("incorrect result")
        games.append({"moves": line, "score": arm["score"]})

    def action(m):
        a, b = m
        return f"{PIECES[v.board[a]]}从 {square(a)} 到 {square(b)}"

    name = f"{g} 批第 {i} 局 · " + " / ".join(
        "负和胜"[int(2 * game["score"])] for game in games
    )
    note = f"第 {t + 1} 手，原局{action(rec['old'])}，两条试验线都改为{action(rec['move'])}。"
    if alt["suffix"] == rec["suffix"]:
        detail = "两条试验线全程相同。"
    else:
        k = next(
            j for j, (a, b) in enumerate(zip(alt["suffix"], rec["suffix"])) if a != b
        )
        detail = f"两条试验线从第 {t + k + 1} 手开始不同。"
    if key in NOTES:
        detail = NOTES[key] + detail
    priority = 0 if key == ("138", 39) else 1 if key in NOTES else 2
    return (priority, 0, name, note, detail), {"own": own[30:], "at": t, "games": games}


def run(output, batches):
    ev.web.setup()
    entries = []
    for archive, runs, source, once in batches:
        with Path(source).open() as f, Path(once).open() as mid:
            alternatives = map(json.loads, mid)
            jobs = ev.data.jobs(archive, runs)
            for job, rec in zip(jobs, map(json.loads, f), strict=True):
                if job[:2] != (rec["group"], rec["game"]):
                    raise ValueError("game out of order")
                if "at" in rec:
                    entry, game = pack(job, rec, next(alternatives))
                    entries.append((entry, game))
            if next(alternatives, None) is not None:
                raise ValueError("extra intervention")
    if not entries:
        raise ValueError("no changes")
    entries.sort(key=lambda pair: pair[0][0])
    studies = [(i, *e[1:]) for i, (e, _) in enumerate(entries, 1)]
    packs = [g for _, g in entries]
    page = render(
        packs,
        studies=studies,
        title="多留一枚棋值得吗？",
        number=142,
        labels=("140", "只改一手", "连续防守"),
        footer="机器对手为带搜索的 061。依次对照 140、只改一手、改后继续防守两轮。只列有改动的对局，仅显示我方棋子和公开事件。",
    )
    with output.open("x") as f:
        f.write(page)
    print(len(packs), "games")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("once", type=Path)
    p.add_argument("--archive", nargs=3, action="append", default=[])
    p.add_argument("--runs", nargs=2, action="append", default=[])
    p.add_argument("--fresh", nargs=4, metavar=("GROUP", "GAMES", "EVAL", "ONCE"))
    args = p.parse_args()
    batches = [(args.archive, args.runs, args.source, args.once)]
    if args.fresh:
        group, games, source, once = args.fresh
        batches.append(([], [(group, games)], source, once))
    run(args.output, batches)
