"""Recreate the three durations and audit the learned selection before rendering."""

import argparse
from pathlib import Path

from junqi.envs.game import private_setup, replay
from junqi.models.reserve import HORIZONS
from scripts import reserve_arena as arena
from scripts.assault_study import render

STUDIES = [
    (
        106,
        0,
        "绕开第一次接触",
        "第 7 手，原版从 E1 炸 D1。只缓一回合，第 9 手又从 E2 炸到 D1，最后还是失旗。",
        "四回合版让原来的炸弹绕到 C4，第 15 手炸开 B4。另一枚炸弹仍能在第 11 手反击。第 37 手师长夺旗。",
    ),
    (
        122,
        1,
        "给两枚炸弹留机会",
        "第 6 手和第 8 手，原版连续用了两枚炸弹。只缓一回合，第 8 手仍然提前用掉一枚。",
        "四回合版第 10 手用师长吃 E1，随后被回吃。第 14 手仍有炸弹反击 I5，旅长第 46 手夺旗。",
    ),
    (
        129,
        1,
        "两条不同的获胜路线",
        "第 14 手，原版从 I1 炸 H1。改变计划后，两枚炸弹先后调到 C2 和 B1。",
        "一回合版第 18 手用炸弹打开 B2，第 46 手夺旗。四回合版先调师长，第 28 手就夺到旗。",
    ),
    (
        28,
        0,
        "立即出手也能赢",
        "第 9 手，G3 炸弹可以攻入 F3。选择保留时，炸弹撤进 H4 行营，下一手对手进到 G3。",
        "两种延迟都让团长回吃时同归于尽，第 94 手失旗。原版第 55 手夺旗。",
    ),
    (
        74,
        1,
        "反例 · 绕路后仍炸同一格",
        "第 6 手原版从 H5 炸 D5。一回合版先走师长，第 8 手再炸 D5。两条路线都在第 34 手夺旗。",
        "四回合版把炸弹移到 E5，第 14 手仍炸 D5，最终落败。拖延没有改变目标。",
    ),
    (
        50,
        0,
        "反例 · 错过了反击",
        "原版第 15 手从 B5 炸 A5。一回合版让炸弹进 C4，但第 17 手又炸向 B4。两条路线都失旗。",
        "四回合版先让工兵打开 B4，对方回吃后再用炸弹反击。第 33 手排长从 B4 夺旗。",
    ),
]

LABELS = ("原版", "一回合", "四回合")


def pack(item, first):
    modes = (*HORIZONS, "learned")
    start = first * len(modes)
    runs = [
        arena.play([item], seat, modes)[start : start + len(modes)] for seat in (0, 1)
    ]
    for (r, d), (s, e) in zip(*runs, strict=True):
        arena.verify(r, s)
        if not d or d != e or not replay(r).is_terminal():
            raise ValueError("invalid replay")
    learned, (at, h) = runs[0][-1]
    selected = HORIZONS.index(h)
    lines = []
    for expected, (r, offer) in zip(HORIZONS, runs[0][:-1], strict=True):
        if offer != [at, expected] or r["events"][:at] != learned["events"][:at]:
            raise ValueError("different opening")
        lines.append({"moves": r["events"], "score": arena.points(r)})
    if (
        lines[selected]["moves"] != learned["events"]
        or lines[0]["moves"][at] == lines[1]["moves"][at]
    ):
        raise ValueError("option mismatch")
    return {"at": at, "games": lines, "own": private_setup(item[2], 0)[30:]}, selected


def run(output):
    arena.setup()
    items = [item for block in arena.blocks("test", 160, 12403) for item in block]
    packs = []
    studies = []
    for n, first, title, note, result in STUDIES:
        entry, k = pack(items[n], first)
        entry["selected"] = k
        packs.append(entry)
        studies.append(
            (n, first, title, "124 探索版选了" + LABELS[k] + "。" + note, result)
        )
    page = render(
        packs,
        studies=studies,
        title="现在就用炸弹吗？",
        number=124,
        labels=LABELS,
        footer="离线机器对局，只显示我方视角。原版是 123 直接得分模型，另两条路线分别在一或四个己方回合内暂缓盲炸，仍可反击。对手使用无搜索的 061。",
    )
    page = page.replace("version = 2,", "version = games[0].selected,").replace(
        "study = e.target.selectedIndex;",
        "study = e.target.selectedIndex; version = games[study].selected;",
    )
    with output.open("x") as f:
        f.write(page)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    run(**vars(p.parse_args()))
