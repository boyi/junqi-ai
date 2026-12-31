"""Add an optional entry on an existing static Junqi landing page.

Stage duel.html alongside index.html first. Write the new HTML to a fresh file
so the operator can compare and publish it without editing a running game.
"""

import argparse
from pathlib import Path

STYLE = """    #duelLink {
      color: #ffe1a0;
      text-decoration: none;
      font-size: 15px;
      line-height: 36px;
      white-space: nowrap;
      border: 1px solid #bfa372;
      border-radius: 7px;
      padding: 0 12px;
    }
    #duelLink:hover, #duelLink:focus-visible { background: #425d4d; }
    .duel #duelLink { display: none; }
    @media (max-width: 480px) {
      nav { gap: 8px; padding: 0 10px; }
      nav h1 { font-size: 17px; letter-spacing: 1px; white-space: nowrap; }
      nav h1 i { margin-right: 6px; }
      nav button { font-size: 14px; padding-inline: 1px; white-space: nowrap; }
      #duelLink { font-size: 14px; padding: 0 7px; line-height: 34px; }
    }
    @media (max-width: 360px) {
      nav h1 i { display: none; }
      nav { gap: 6px; }
    }
"""
LINK = """      <a id="duelLink" href="./duel.html" target="_blank" rel="noopener"
         title="与 061 换边下两局，可选择不参加评估（新窗口）">双局挑战</a>
"""


def linked(home, duel):
    if any(
        token not in duel
        for token in ('id="guest"', 'id="join"', "/duel.html", "TACTIC-061")
    ):
        raise ValueError("expected the voluntary 061 challenge")
    style, nav = "  </style>", "    </nav>"
    if (
        home.count(style) != 1
        or home.count(nav) != 1
        or 'id="review"' not in home
        or 'id="duelLink"' in home
    ):
        raise ValueError("unexpected or already linked home")
    return home.replace(style, STYLE + style).replace(nav, LINK + nav)


def linked114(home, duel):
    """Keep the original 061 link and board. Add a new tab by the model selector."""
    if any(
        key not in duel
        for key in ('id="join"', 'id="guest"', "/duel-114.html", "./114/api")
    ):
        raise ValueError("expected the voluntary 114 challenge")
    marker = '        <a id="trial" hidden></a>'
    if home.count(marker) != 1 or 'href="./duel-114.html"' in home:
        raise ValueError("unexpected or already linked home")
    link = (
        '        <a href="./duel-114.html" target="_blank" rel="noopener"\n'
        '           style="display:block;color:#205544;margin:0 0 10px;font-weight:600">'
        "挑战 114 · 两局换边 ↗</a>\n"
    )
    return home.replace(marker, link + marker)


def linked119(home, duel):
    """Invite players during setup only. Preserve both older challenge links."""
    if any(
        key not in duel
        for key in ('id="join"', 'id="guest"', "/duel-119.html", "./119/api")
    ):
        raise ValueError("expected the voluntary 119 challenge")
    style = "  </style>"
    board = '      <div id="board"></div>'
    if (
        home.count(style) != 1
        or home.count(board) != 1
        or 'id="begin"' not in home
        or 'id="offer119"' in home
        or 'href="./duel-119.html"' in home
    ):
        raise ValueError("unexpected or already linked home")
    css = """    #offer119 {
      display: flex; align-items: center; justify-content: space-between;
      min-height: 42px; margin: 0 0 10px; padding: 0 14px;
      border-radius: 9px; background: #205544; color: #fff6e4;
      text-decoration: none; font-size: 15px;
    }
    #offer119 span { color: #f4dfb1; font-size: 13px; }
    #offer119:hover, #offer119:focus-visible { background: #326751; }
    body:has(#begin[hidden], #review.active, #challenge:not([hidden])) #offer119 {
      display: none;
    }
"""
    invite = """      <a id="offer119" href="./duel-119.html" target="_blank" rel="noopener">
        <strong>挑战 AI 119</strong><span>两局换边 · 可只试玩 ↗</span>
      </a>
"""
    return home.replace(style, css + style).replace(board, invite + board)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    p.add_argument("output", type=Path)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--add-114", action="store_true")
    group.add_argument("--add-119", action="store_true")
    args = p.parse_args()
    transform = linked114 if args.add_114 else linked
    page = "duel-114.html" if args.add_114 else "duel.html"
    if args.add_119:
        transform, page = linked119, "duel-119.html"
    result = transform(
        *((args.directory / f).read_text(encoding="utf8") for f in ("index.html", page))
    )
    with args.output.open("x", encoding="utf8") as stream:
        stream.write(result)
