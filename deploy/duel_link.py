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


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    result = linked(
        *(
            (args.directory / f).read_text(encoding="utf8")
            for f in ("index.html", "duel.html")
        )
    )
    with args.output.open("x", encoding="utf8") as stream:
        stream.write(result)
