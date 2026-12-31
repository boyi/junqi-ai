"""Render selected 123 regressions using the existing offline 122 replay board."""

import argparse
import json
from pathlib import Path

from junqi.envs.game import private_setup, replay
from scripts import assault_arena as arena

STUDIES = [
    (
        42,
        1,
        "让工兵先上",
        "第 34 手，师长先从 B5 退到 C4。工兵排掉 B4 后被回吃，师长再从行营进入 B4。",
        "原策略在第 61 手丢旗。保住师长后，第 40 手夺旗。",
    ),
    (
        86,
        0,
        "抢到军旗前一格",
        "第 33 手，师长放弃进攻 A5 的暗子，走到空着的 B4。",
        "原局第 38 手丢旗。改走后对方仍在进攻，师长第 35 手抢先夺旗。",
    ),
    (
        34,
        1,
        "连续判断救回一盘",
        "第 34 手，司令退到 C2。只判断一次时，下一回合又攻入 B2 阵亡。",
        "再判断时改吃 C3，随后吃 B3。虽然第 42 手仍在 B2 阵亡，但结局变了。",
    ),
    (
        39,
        0,
        "再次干预也会坏事",
        "两条改进路线都在第 25 手把师长从 B5 调到 C4。",
        "第 27 手，判断一次的版本攻 B4，三次版却攻 C3。师长都阵亡了，只有前者最终夺旗。",
    ),
    (
        96,
        1,
        "迟一手仍然撞雷",
        "第 70 手，军长离开 B1，第 72 手又冲进同一格 B2。",
        "原策略用工兵排雷后第 98 手取胜。延迟进攻后第 121 手丢旗。",
    ),
    (
        116,
        1,
        "放过可以吃下的棋",
        "第 38 手，原策略直接吃 B4，下一手双方兑子。新策略绕到 A5，随后吃下 A4 的棋。",
        "A4 不是军旗。原策略第 132 手获胜，改走后第 59 手丢旗。",
    ),
]


def pack(item, first):
    base = 3 * first
    lines = []
    for (r, d), (s, e) in zip(
        arena.play([item], 0)[base : base + 3],
        arena.play([item], 1)[base : base + 3],
        strict=True,
    ):
        arena.verify(r, s)
        if d != e or not replay(r).is_terminal():
            raise ValueError("inconsistent study")
        lines.append({"moves": r["events"], "score": arena.points(r)})
    for t, events in enumerate(zip(*(line["moves"] for line in lines))):
        if events[0] != events[1] or events[0] != events[2]:
            if any(e[0] for e in events):
                raise ValueError("opponent changed first")
            return {"at": t, "own": private_setup(item[2], 0)[30:], "games": lines}
    raise ValueError("expected a divergence")


def render(
    packs,
    *,
    studies=STUDIES,
    title="大子要不要抢攻？",
    number=123,
    labels=("原版", "一次", "三次"),
    footer="离线机器对局，对手使用不带搜索的 061。原版直接使用网络首选，另两版分别在前 1 次或前 3 次符合条件时比较两种走法。只显示我方视角。",
):
    template = Path(__file__).resolve().parents[1] / "docs/TACTIC-122.html"
    page = template.read_text()

    def section(start, end, value):
        nonlocal page
        left = page.index(start) + len(start)
        right = page.index(end, left)
        page = page[:left] + value + page[right:]

    section(
        'id="example">',
        "</select>",
        "".join(
            f"<option>{k:02}　{entry[2]}</option>" for k, entry in enumerate(studies, 1)
        ),
    )
    section(
        "const games = ",
        "const $ =",
        json.dumps(packs, separators=(",", ":")) + ";\n    ",
    )
    notes = [[f"第 {n} 组 · {name}", text, end] for n, _, name, text, end in studies]
    section(
        "const studies = ",
        "let study =",
        json.dumps(notes, ensure_ascii=False) + ";\n    ",
    )
    section(
        "均为",
        "</footer>",
        footer,
    )
    page = page.replace("回防，还是保留反击？", title).replace(
        "双人暗棋　 /　 TACTIC 122　 /　 离线实验",
        f"双人暗棋 · TACTIC {number} · 离线复盘",
    )
    marker = "pack.games.push(pack.games[pack.selected]);"
    if page.count(marker) != 1:
        raise ValueError("incompatible board template")
    page = page.replace(marker, "")
    for tag, name in zip(("119", "121", "122"), labels, strict=True):
        page = page.replace(f'">{tag}</button>', f'">{name}</button>').replace(
            f'"{tag}"', f'"{name}"'
        )
    return page


def run(output):
    root = Path(__file__).resolve().parents[1]
    arena.setup(root / "configs/assault123.json")
    groups = [
        item for group in arena.games.blocks("test", 128, 4500123) for item in group
    ]
    packs = [pack(groups[n], first) for n, first, *_ in STUDIES]
    with output.open("x") as f:
        f.write(render(packs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    run(**vars(parser.parse_args()))
