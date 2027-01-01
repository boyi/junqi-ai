"""Three private-view puzzles. Never export a referee board, sampler ranks or volunteer data."""

import argparse
import json
from pathlib import Path

from junqi.envs.game import Memory
from scripts import arbiter_cases as cases
from scripts import outlast_study as page

NOTES = {
    ("147", 5): (
        "师长在 J5",
        "D5 只可能是师长或军长。原局成功兑掉师长，这一线最终赢了。换成第一套模拟敌阵，进攻却直接损失师长。",
    ),
    ("150", 181): (
        "工兵在 K5",
        "工兵沿铁路转弯打 F4，原局白送。走到 D5 保住工兵，这一次赢了。能兑掉一个子，也不等于换完还能夺旗。",
    ),
    ("152", 114): (
        "排长在 B1",
        "战史已排除对面是工兵，打 B3 最好只能互兑。原局排长阵亡，改走 B2 后赢了。",
    ),
}


def outcomes(path):
    groups = {k: [] for k in NOTES}
    with path.open() as src:
        for line in src:
            if line.startswith("{"):
                r = json.loads(line)
                rows = groups[tuple(r["case"])]
                if (
                    r["draw"] != len(rows)
                    or r["result"] not in (2, 3)
                    or len(r["scores"]) != 2
                    or any(x not in (0, 0.5, 1) for x in r["scores"])
                ):
                    raise ValueError("bad draw or score")
                rows.append(r)
    if any(len(rows) != 12 for rows in groups.values()):
        raise ValueError("incomplete study")
    return groups


def decorate(html):
    edits = [
        (
            "<article>",
            '<div class="row"><button id="fight">下一次交战</button><button id="other">下一题</button></div><article>',
        ),
        (
            'let caption = "初始布阵";',
            'let caption = $("quiz").hidden ? "初始布阵" : "第 " + (at+1) + " 手待选";',
        ),
        (
            '$("board").innerHTML = svg;',
            """$("board").innerHTML = svg;
      $("fight").disabled = done;
      $("fight").textContent = g.moves.some((e,k)=>k>=at && e[3]) ? "下一次交战" : "看终局";""",
        ),
        (
            'const pack = games[study];\n      $("question")',
            'version=0;\n      const pack = games[study];\n      $("question")',
        ),
        ("version = i===2 ? 1 : i;", "version = i===2 ? 0 : i;"),
        ("原着得分更高", "进攻得分更高"),
        ("改走后得分更高", "退让得分更高"),
        (
            '$("skip").onclick = ()=>reveal(2);',
            """$("skip").onclick = ()=>reveal(2);
    $("other").onclick=()=>{
      study=(study+1)%games.length;
      $("example").selectedIndex=study;
      ask();
    };
    $("fight").onclick=()=>{
      const moves=games[study].games[version].moves;
      const t=moves.findIndex((e,i)=>i>=at && e[3]);
      update(t<0?moves.length:t+1);
    };""",
        ),
    ]
    for old, new in edits:
        if html.count(old) != 1:
            raise ValueError("different study template")
        html = html.replace(old, new)
    return html


def public_line(own, g):
    """Only absolute public events and our own mobility may reach the page."""
    if (
        set(g) != {"moves", "score", "active"}
        or g["score"] not in (0, 0.5, 1)
        or not g["moves"]
    ):
        raise ValueError("unexpected line")
    mem = Memory([0] * 30 + own, 0, g["moves"][0][0])
    enemy_revealed = False
    for e, n in zip(g["moves"], g["active"], strict=True):
        if (
            len(e) != 6
            or any(type(x) is not int for x in e)
            or not 0 <= e[1] < 60
            or not 0 <= e[2] < 60
            or e[3] not in range(5)
            or e[4] not in (-1, 56, 58)
            or e[5] not in (-1, 1, 3)
        ):
            raise ValueError("invalid public event")
        side, i, j, outcome, ours, theirs = e
        sign = -1 if side else 1
        if (
            side != mem.turn
            or sign * mem.board[i] <= 0
            or sign * mem.board[j] > 0
            or bool(outcome) != bool(mem.board[j])
        ):
            raise ValueError("inconsistent public event")
        lost_own = outcome in ((1, 3) if side else (2, 3))
        own_general = mem.board[j if side else i] == 9
        if ours != (mem.board.index(12) if lost_own and own_general else -1):
            raise ValueError("wrong own flag")
        if theirs >= 0:
            if (
                enemy_revealed
                or outcome not in ((2, 3) if side else (1, 3))
                or mem.board[theirs] != -13
                or mem.moved[theirs]
            ):
                raise ValueError("unexpected enemy flag")
            enemy_revealed = True
        moves = mem.decision().actions if not e[0] else None
        if moves is not None and tuple(e[1:3]) not in moves:
            raise ValueError("illegal AI move")
        if n != (len({i for i, _ in moves}) if moves is not None else None):
            raise ValueError("unverified mobility")
        mem.push(e)


def render(packs, groups):
    studies = []
    for n, (key, p) in enumerate(zip(cases.CASES, packs, strict=True), 1):
        t, hit, wait = cases.CASES[key]
        rows = groups[key]
        h = p["games"][0]["moves"]
        if (
            set(p) != {"own", "at", "games"}
            or len(p["own"]) != 30
            or not all(type(r) is int and 0 <= r <= 12 for r in p["own"])
            or p["at"] != t
        ):
            raise ValueError("unexpected study input")
        for g, m in zip(p["games"], (hit, wait, hit), strict=True):
            public_line(p["own"], g)
            if g["moves"][:t] != h[:t] or tuple(g["moves"][t][1:3]) != m:
                raise ValueError("not a public comparison")
        alt = p["games"][2]
        if (
            alt["score"] != rows[0]["scores"][0]
            or alt["moves"][t][3] != rows[0]["result"]
        ):
            raise ValueError("not the first alternative")
        if [x["score"] for x in p["games"][:2]] != (
            [1, 0] if key[0] == "147" else [0, 1]
        ) or h[t][3] != (3 if key[0] == "147" else 2):
            raise ValueError("different exercise")
        name, note = NOTES[key]
        traded = sum(r["result"] == 3 for r in rows)
        a, b = (sum(r["scores"][k] for r in rows) for k in (0, 1))
        studies.append(
            (
                n,
                0,
                name,
                note,
                f"另换 12 套符合战史的敌阵。进攻兑子 {traded} 次，白送 {12 - traded} 次。进攻共 {a:g} 分，退让共 {b:g} 分。胜 1 分，和半分。",
            )
        )
    html = page.render(
        packs,
        studies=studies,
        title="要不要碰这枚暗子？",
        number=155,
        labels=("原局进攻", "原局退让", "换阵进攻"),
        footer="机器棋谱。前两条用原敌阵，第三条用第一套模拟敌阵。双方各自看暗棋，样本很少，不能当作真实胜率。",
    )
    return decorate(page.exercise(html, defence=True))


def run(lines, log, output):
    html = render(json.loads(lines.read_text()), outcomes(log))
    with output.open("x") as dst:
        dst.write(html)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("lines", "log", "output"):
        p.add_argument(name, type=Path)
    run(**vars(p.parse_args()))
