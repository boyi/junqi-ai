"""Historical intervention. Move a senior officer out of the unused headquarters."""

import argparse
from collections import Counter
from pathlib import Path

from scripts import lineup_fit as fit
from scripts import lineup_match as match
from scripts import lineup_report as report
from scripts import reexposure_games as games
from scripts.replan_eval import summary


def release(score, h):
    """Change exactly two cells without looking at the opponent or initiative."""
    q = 54 - h.index(12)
    if not 7 <= h[q] <= 9:
        return

    def option(i):
        a = list(h)
        a[i], a[q] = a[q], a[i]
        return a

    # Flag-relative tie breaking preserves reflection.
    indexes = range(30) if q == 28 else match.mirror(list(range(30)))
    return max((option(i) for i in indexes if 2 <= h[i] <= 4), key=score)


def trials(paths, score):
    saved = []
    seen = set()
    for tag, path in zip(fit.PAST, paths, strict=True):
        rows = games.stream(path)
        for a, b in zip(rows, rows, strict=True):
            if (a["group"], b["group"], a["first"], b["first"]) != (
                tag,
                tag,
                0,
                1,
            ) or a["board"] != b["board"]:
                raise ValueError("bad control pair")
            h = a["board"][30:]
            revised = release(score, h)
            if revised is None:
                continue
            if release(score, match.mirror(h)) != match.mirror(revised):
                raise ValueError("asymmetric release")
            k = match.identity(revised)
            if k in seen:
                raise ValueError("repeated deployment")
            seen.add(k)
            board = a["board"][:30] + revised
            for g in (a, b):
                saved.append((g, (tag, g["game"], board, g["first"])))
    # These edits are intentionally near their sources. Never allow an exact match.
    for _, _, board, _ in games.schedule(
        (*fit.TRAIN, *fit.PAST, *games.CAMP, *games.LINEUP)
    ):
        if any(
            match.identity(half) in seen
            for half in (board[30:], games.flip(board)[30:])
        ):
            raise ValueError("edited deployment already played")
    return saved


def square(g, h):
    (i,) = (
        i for i in range(30, 60) if 7 <= h["board"][i] <= 9 and 2 <= g["board"][i] <= 4
    )
    return i


def officer(site, line):
    """Referee only. Do not follow another token after a loss or exchange."""
    for k, (s, i, j, c, *_) in enumerate(line, 1):
        if s and j == site:
            yield k, i, j, c
            if c in (1, 3):
                return
        if not s and i == site:
            yield k, i, j, c
            if c in (2, 3, 4):
                return
            site = j


def analyze(rows, search, example):
    a, b = zip(*rows, strict=True)
    print(
        "roles",
        len(rows),
        "delta",
        summary([g["score"] for g in b], [g["score"] for g in a], 2),
    )
    print("move to row", Counter(square(g, h) // 5 for g, h in rows[::2]))
    captured = 0
    for g, h in rows:
        path = list(officer(square(g, h), h["events"]))
        if path and path[-1][-1] == 4:
            captured += 1
            print("officer captured flag", g["group"], g["game"], path[-1])
    print("captures", captured)
    for f in (0, 1):
        print(
            "initiative",
            f,
            sum(h["score"] - g["score"] for g, h in rows if g["first"] == f),
        )
    for name, gameset in (("control", a), ("revised", b)):
        stats = Counter()
        for g in gameset:
            stats.update(
                report.inspect(search, g, example == [g["group"], str(g["game"])])
            )
        print(name, Counter(g["score"] for g in gameset), stats)
    for g, h in rows:
        if g["score"] != h["score"]:
            print(g["group"], g["game"], g["score"], h["score"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("paths", nargs=len(fit.PAST), type=Path)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--report", action="store_true")
    p.add_argument("--example", nargs=2)
    a = p.parse_args()
    controls, jobs = zip(*trials(a.paths, fit.load(a.model)), strict=True)
    if not a.report:
        games.write(a.output, a.workers, games.reference, jobs)
    games.ev.web.setup()
    lines = match.read(a.output, jobs)
    analyze(
        list(zip(controls, lines, strict=True)),
        games.ev.web.player.actor.search,
        a.example,
    )
