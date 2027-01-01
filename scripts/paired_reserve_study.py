"""Public replay of fixed alternatives under twelve compatible deployments."""

import argparse
import json
from collections import Counter
from pathlib import Path

from junqi.envs.game import private_setup
from junqi.search import outlast
from scripts import paired_reserve_deep as deep
from scripts.assault_study import render
from scripts.entry_study import exercise

ev = deep.ev

CASES = [
    (
        "工兵该不该冲到 C5？",
        "工兵从 G4 进 C5，马上被 C4 吃掉。改从 G4 转到 I1，随后回到 J2，最后守和。",
    ),
    (
        "团长出营还是旅长上铁路？",
        "团长 C2 → B1，随后经 B3 进 C4，最后在 B1 吃掉对手的最后一枚活子。旅长 L5 → K5 则走和。",
    ),
    (
        "旅长被盯住，军长还要守旗吗？",
        "军长 K2 → K4，旅长在 B5 与来子互兑。改走旅长 B5 → C4 后，军长仍要及时回防。两种路线都走和。",
    ),
]


def arm(board, first, prefix, m, suffix, score):
    h = prefix + suffix
    if suffix[0] != [0, *m, 0, -1, -1] or ev.arena.result(board, first, h) != score:
        raise ValueError("invalid public line")
    return {"moves": h, "score": score}


def records(source, pairs, deep_lines):
    items = {}
    with source.open() as f:
        for g in map(json.loads, f):
            key = (g["group"], g["game"])
            if key in deep.CASES:
                if key in items:
                    raise ValueError("duplicate control")
                items[key] = g
    packs = []
    with deep_lines.open() as f:
        for args, r in zip(deep.jobs(source, pairs), map(json.loads, f), strict=True):
            key, i, b, first, h, q = args
            if (r["group"], r["game"], r["sample"], r["at"]) != (*key, i, len(h)):
                raise ValueError("wrong draw")
            if i == 0:
                g = items[key]
                actual = g["board"]
                alt = outlast.Player(ev.web.player, extend=True)
                line, y = ev.arena.play(alt, actual, first, 0, prefix=h)
                if ev.arena.play(alt, actual, first, 1, prefix=h) != (line, y):
                    raise ValueError("reference not reproducible")
                packs.append(
                    {
                        "at": len(h),
                        "own": private_setup(actual, 0)[30:],
                        "games": [
                            arm(
                                actual,
                                first,
                                h,
                                q.old,
                                g["events"][len(h) :],
                                g["score"],
                            ),
                            arm(actual, first, h, q.move, line[len(h) :], y),
                        ],
                    }
                )
            for label, m in (("old", q.old), ("new", q.move)):
                data = r[label]
                packs[-1]["games"].append(
                    arm(b, first, h, m, data["line"], data["score"])
                )
    if len(packs) != 3 or any(len(p["games"]) != 26 for p in packs):
        raise ValueError("incomplete display")
    return packs


STYLE = """
    #draws {display:grid;grid-template-columns:repeat(6,minmax(0,1fr));gap:5px;margin:6px 0}
    #draws button {padding:4px 0;font-size:14px;line-height:1.45;letter-spacing:1px}
    #draws span {display:block;font-size:11px;font-weight:500;letter-spacing:0}
    #draws button[data-mark="old"]:not([aria-pressed=true]) {background:#fae8bd}
    #draws button[data-mark="new"]:not([aria-pressed=true]) {background:#cde9db}
    #summary {font-size:14px;margin:2px 0}
    #quiz .row button {min-height:44px}
    #versions button small {white-space:nowrap}
    #join140 {display:inline-block;color:#155b49;font-weight:650;padding:6px 0}
    #answer {display:block}
    #readout {margin-top:6px}
    #switch {align-items:center;justify-content:space-between}
    #switch button {font-size:13px;flex:none;padding:4px 10px}
    #switch strong {font-size:15px}
    @media(max-width:355px){#draws{gap:3px}#draws button{font-size:13px}}
"""

CONTROLS = """
      <div id="switch" class="row"><strong id="army"></strong>
        <button id="resetArmy">原局</button><button id="repeat">重新选招</button></div>
"""

GRID = """
      <div id="jumpRow" hidden><div class="row"><button id="jump"></button></div>
        <small id="difference"></small></div>
      <details open><summary>换一套暗阵看结果</summary>
        <p id="summary"></p>
        <small>点选编号。每格左为原着，右为保子，均按我方计。</small>
        <div id="draws" aria-label="十二套相容暗阵"></div>
      </details>
"""

DIALOG = """
    function compareArmy(pack) {
      $("jumpRow").hidden=!pack.army;
      if(!pack.army)return;
      const original=pack.all[version].moves, alt=pack.games[version].moves;
      let k=pack.at;
      const end=Math.min(original.length,alt.length);
      while(k<end && original[k].every((x,i)=>x===alt[k][i])) k++;
      const describe=m=>m ? cell(m[1])+" → "+cell(m[2])+[""," 吃子"," 阵亡"," 互兑"," 夺旗"][m[3]] : "已终局";
      const jump=$("jump");
      jump.disabled=k===end && original.length===alt.length;
      jump.textContent=jump.disabled ? "与原局走法相同" : "跳到第 "+(k+1)+" 手的差异";
      $("difference").textContent=jump.disabled ? "" : "原局 "+describe(original[k])+"，本阵 "+describe(alt[k])+"。";
      jump.onclick=()=>update(k+1);
    }
    function pair(n) {
      const pack=games[study];
      pack.games=pack.all.slice(2*n,2*n+2);
      pack.army=n;
      $("army").textContent=n ? "暗阵 "+n+" / 12" : "原局";
      $("resetArmy").disabled=!n;
      Array.from($("draws").children).forEach((el,k)=>el.setAttribute("aria-pressed",n===k+1));
      update(pack.at);
    }
    function ask() {
      $("quiz").hidden=false;
      $("review").hidden=true;
      version=0;
      pair(0);
      const pack=games[study];
      $("question").textContent="第 "+(pack.at+1)+" 手，你会怎么走？";
      ["firstMove","secondMove"].forEach((id,i)=>{
        const [,a,b]=pack.games[i].moves[pack.at];
        $(id).textContent=cell(a)+" → "+cell(b);
      });
    }
    function reveal(i) {
      const pack=games[study];
      $("quiz").hidden=true;
      $("review").hidden=false;
      version=i===2 ? 0 : i;
      $("answer").textContent=i===2 ? "比较原着和保子" : "你选了 "+$(i ? "secondMove":"firstMove").textContent+"。";
      const panel=$("draws");
      panel.replaceChildren();
      let keep=0, rescue=0;
      const result=y=>["负","和","胜"][2*y];
      for(let n=1;n<=12;n++){
        const a=pack.all[n*2].score, b=pack.all[n*2+1].score;
        const btn=document.createElement("button");
        const index=document.createElement("span");
        index.textContent=String(n).padStart(2,"0");
        btn.append(index, result(a)+" "+result(b));
        btn.dataset.mark=a>b?"old":a<b?"new":"same";
        btn.setAttribute("aria-label","暗阵 "+n+"，原着"+result(a)+"，保子"+result(b));
        btn.onclick=()=>pair(n);
        panel.append(btn);
        if(a>b) keep++;
        if(a<b) rescue++;
      }
      $("summary").textContent="原着更好 "+keep+" 套，保子更好 "+rescue+" 套，同分 "+(12-keep-rescue)+" 套。";
      pair(0);
    }
    $("firstMove").onclick=()=>reveal(0);
    $("secondMove").onclick=()=>reveal(1);
    $("skip").onclick=()=>reveal(2);
    $("resetArmy").onclick=()=>pair(0);
    $("repeat").onclick=ask;
    ask();
"""


def page(packs):
    studies = [
        (i, 0, name, note, "同一公开局面，暗子身份仍有多种可能。")
        for i, (name, note) in enumerate(CASES, 1)
    ]
    text = exercise(
        render(
            packs,
            studies=studies,
            number=150,
            title="换个暗阵，还走这手吗？",
            labels=("原着", "保子", "其他"),
            footer="机器棋。固定公开棋谱和我方布局，双方带搜索走到终局。12 套抽样不代表真人分布。",
        ),
        defence=True,
    )
    a = text.index("    function ask()")
    text = text[:a] + DIALOG + text[text.index("</script>", a) :]
    a = text.index('    $("candidate").onclick')
    text = text[:a] + text[text.index('    $("prev").onclick', a) :]
    for before, after in [
        ("</style>", STYLE + "</style>"),
        (
            '$("readout").textContent = caption;',
            '$("readout").textContent = caption; compareArmy(pack);',
        ),
        ('<div class="row" id="versions"', CONTROLS + '<div class="row" id="versions"'),
        ('<button id="candidate">其他</button>', ""),
        ('["original", "camp", "candidate"]', '["original", "camp"]'),
        ("<article>", GRID + "<article>"),
        (
            "const cell = (i)",
            "for(const pack of games) pack.all=pack.games;\n    const cell = (i)",
        ),
        (
            'let caption = "初始布阵";',
            'let caption = $("quiz").hidden ? "初始布阵" : "第 "+(at+1)+" 手待选";',
        ),
        (
            "$(id).textContent = studies[study][k]",
            '$(id).textContent = pack.army && k===1 ? "我方布阵和此前棋谱相同。沿着箭头看对手的应手和战果如何改变。" : studies[study][k]',
        ),
        ("</footer><p><a href=", '</footer></div><p><a id="join140" href='),
        ("每局可自愿参加评估</small></p></div>", "每局可自愿参加评估</small></p>"),
    ]:
        if text.count(before) != 1:
            raise ValueError("replay template changed: " + before)
        text = text.replace(before, after)
    return text


def compare(draws, deep_lines):
    """Check the hybrid's first replies against the fully searched samples."""
    cases = {}
    with draws.open() as f:
        for r in map(json.loads, f):
            key = r["group"], r["game"]
            if key in deep.CASES:
                if key in cases:
                    raise ValueError("duplicate forecast")
                cases[key] = r
    with deep_lines.open() as f:
        stream = map(json.loads, f)
        for case in deep.CASES:
            r = cases[case]
            totals = Counter()
            if len(r["fast"]) != deep.sim.COUNT:
                raise ValueError("incomplete samples")
            for i, (fast, searched) in enumerate(
                zip(r["fast"], r["searched"], strict=True)
            ):
                actual = next(stream, None)
                if not actual or (
                    actual["group"],
                    actual["game"],
                    actual["sample"],
                    actual["at"],
                ) != (*case, i, r["at"]):
                    raise ValueError("misaligned searched sample")
                for arm, name in enumerate(("old", "new")):
                    line = actual[name]["line"]
                    reply = line[1] if len(line) > 1 else []
                    if reply != searched[4 + arm]:
                        raise ValueError("not the same opponent reply")
                    totals["fast reply matches"] += int(reply == fast[4 + arm])
                    for k, pair in (("fast", fast), ("searched", searched)):
                        totals[k + " result matches"] += int(
                            actual[name]["score"] == pair[arm]
                        )
                delta = actual["new"]["score"] - actual["old"]["score"]
                totals["full"] += delta
                for k, pair in (("fast", fast), ("searched", searched)):
                    totals[k] += pair[1] - pair[0]
                    totals[k + " squared"] += (pair[1] - pair[0] - delta) ** 2
            print(case, dict(totals))
        if next(stream, None) is not None:
            raise ValueError("unexpected sample")


def run(source, pairs, draws, deep_lines, output):
    compare(draws, deep_lines)
    ev.web.setup()
    html = page(records(source, pairs, deep_lines))
    with output.open("x") as f:
        f.write(html)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for k in ("source", "pairs", "draws", "deep_lines", "output"):
        parser.add_argument(k, type=Path)
    run(**vars(parser.parse_args()))
