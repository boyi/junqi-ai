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


def linked140(home, duel):
    """Share the old setup-only invitation area without moving the board."""
    required = (
        'id="join"',
        'id="guest"',
        "/duel-140.html",
        "./140/api",
        'href="./140.html"',
    )
    if not all(x in duel for x in required):
        raise ValueError("expected the voluntary 140 challenge")
    existing = """      <a id="offer119" href="./duel-119.html" target="_blank" rel="noopener">
        <strong>挑战 AI 119</strong><span>两局换边 · 可只试玩 ↗</span>
      </a>"""
    style = "  </style>"
    if (
        home.count(existing) != 1
        or home.count(style) != 1
        or 'id="offer140"' in home
        or 'href="./duel-140.html"' in home
        or "#offer119 {" not in home
        or 'id="begin"' not in home
    ):
        raise ValueError("unexpected or already linked home")
    css = """    #duelChoices { display:flex; gap:8px; margin-bottom:10px; }
    #duelChoices a { min-height:42px; display:flex; align-items:center;
      border-radius:9px; text-decoration:none; font-size:15px; }
    #offer140 { flex:1; justify-content:space-between; padding:0 12px;
      background:#205544; color:#fff6e4; }
    #offer140 span { color:#f4dfb1; font-size:13px; }
    #duelChoices #offer119 { margin:0; padding:0 10px; color:#205544;
      background:#f0eadc; border:1px solid #b9b6a5; font-size:14px; }
    #offer140:is(:hover,:focus-visible) { background:#326751; }
    #duelChoices #offer119:is(:hover,:focus-visible) { background:#e3dcc9; }
    body:has(#begin[hidden], #review.active, #challenge:not([hidden])) #duelChoices {
      display:none;
    }
    @media(max-width:360px) {
      #duelChoices { gap:5px; }
      #duelChoices #offer119 { padding:0 6px; font-size:13px; }
      #duelChoices #offer140 { padding:0 8px; font-size:14px; }
      #offer140 span { font-size:12px; }
    }
"""
    links = """      <div id="duelChoices">
        <a id="offer140" href="./duel-140.html" target="_blank" rel="noopener">
          <strong>挑战 AI 140</strong><span>两局换边 · 可试玩 ↗</span>
        </a>
        <a id="offer119" href="./duel-119.html" target="_blank" rel="noopener">AI 119 ↗</a>
      </div>"""
    return home.replace(style, css + style).replace(existing, links)


def linked180(home, duel):
    return _upgrade140(home, duel, "180")


def linked191(home, duel):
    return _upgrade140(home, duel, "191")


def _upgrade140(home, duel, version):
    """Promote one newer challenge while keeping the earlier setup links."""
    route = f'["/duel-{version}.html", "{version}", "./{version}/api"]'
    if not all(x in duel for x in ('id="join"', 'id="guest"', route)):
        raise ValueError(f"expected the voluntary {version} challenge")
    offer = """        <a id="offer140" href="./duel-140.html" target="_blank" rel="noopener">
          <strong>挑战 AI 140</strong><span>两局换边 · 可试玩 ↗</span>
        </a>"""
    if (
        home.count(offer) != 1
        or home.count('id="duelChoices"') != 1
        or home.count('href="./duel-119.html"') != 1
        or f'href="./duel-{version}.html"' in home
        or f'id="offer{version}"' in home
        or home.count("  </style>") != 1
    ):
        raise ValueError("unexpected or already linked home")
    links = f"""        <a id="offer{version}" href="./duel-{version}.html" target="_blank" rel="noopener">
          <strong>挑战 AI {version}</strong><span>换边试玩 ↗</span>
        </a>
        <a id="offer140" href="./duel-140.html" target="_blank" rel="noopener">AI 140 ↗</a>"""
    css = f"""    #offer{version} {{ flex:1; justify-content:space-between; gap:4px; padding:0 12px;
      background:#205544; color:#fff6e4; }}
    #offer{version} span {{ color:#f4dfb1; font-size:13px; }}
    #offer{version}:is(:hover,:focus-visible) {{ background:#326751; }}
    #duelChoices #offer140 {{ flex:none; padding:0 10px; color:#205544;
      background:#f0eadc; border:1px solid #b9b6a5; font-size:14px; }}
    #duelChoices #offer140:is(:hover,:focus-visible) {{ background:#e3dcc9; }}
    @media(max-width:420px) {{
      #duelChoices #offer140, #duelChoices #offer119 {{padding:0 6px; font-size:13px;}}
      #offer{version} {{ padding:0 8px; font-size:14px; justify-content:center; }}
      #offer{version} span {{display:none;}}
    }}
"""
    return home.replace(offer, links).replace("  </style>", css + "  </style>")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    p.add_argument("output", type=Path)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--add-114", action="store_true")
    group.add_argument("--add-119", action="store_true")
    group.add_argument("--add-140", action="store_true")
    group.add_argument("--add-180", action="store_true")
    group.add_argument("--add-191", action="store_true")
    args = p.parse_args()
    transform = linked114 if args.add_114 else linked
    page = "duel-114.html" if args.add_114 else "duel.html"
    if args.add_119:
        transform, page = linked119, "duel-119.html"
    if args.add_140:
        transform, page = linked140, "duel-140.html"
    if args.add_180:
        transform, page = linked180, "duel-180.html"
    if args.add_191:
        transform, page = linked191, "duel-191.html"
    result = transform(
        *((args.directory / f).read_text(encoding="utf8") for f in ("index.html", page))
    )
    with args.output.open("x", encoding="utf8") as stream:
        stream.write(result)
