"""Private, version-specific duel audit. Emits aggregates only, never browser IDs."""

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from junqi.audit_tactics import inspect, inspect_deep
from junqi.envs.game import BOARD, CAMPS, RULES, Memory, private_setup, replay, rotate
from junqi.human import directory, engine_version, fingerprint
from junqi.search.flag_window import windows
from junqi.search.guard import entrances
from junqi.search.rescue import Defence

ADJACENT = entrances(1) | entrances(3)


def assess(v, move):
    """Freeze tactical labels before seeing any response or result."""
    if move not in v.actions:
        raise ValueError("illegal recorded move")
    counts = inspect(v, move) + inspect_deep(v, move)
    if move[0] in CAMPS and move[1] not in CAMPS:
        counts["left_camp"] += 1
    if move[1] in CAMPS and move[0] not in CAMPS:
        counts["entered_camp"] += 1
    defence = Defence(v)
    if not defence.check([move], 2, True) and defence.check(v.actions, 2, True):
        counts["other_holds_two"] += 1
        if defence.check([move], 2, False):
            counts["provable_loss_with_defence"] += 1
    quiet = [a for a in v.actions if a[1] in ADJACENT and not v.board[a[1]]]
    if quiet:
        hits = windows(v, quiet)
        if any(hits.values()):
            certain = any(ranks == {12} for ranks in defence.guard.known.values())
            kind = "known" if certain else "conditional"
            counts[kind + "_opportunity"] += 1
            if hits.get(move):
                counts[kind + "_taken"] += 1
    return counts


def review(rec):
    """Only the referee verifies both setups. The decision input has one private half."""
    ai = 1 - rec["side"]
    game = replay(rec)
    if not game.is_terminal() or rec["players"] != (
        ["a", "human"] if ai == 0 else ["human", "a"]
    ):
        raise ValueError("invalid game or seats")
    mem = Memory(private_setup(rec["initial"], ai), ai, rec["first"])
    total = Counter(games=1)
    for t, event in enumerate(rec["events"]):
        if event[0] == ai:
            before = assess(mem.decision(), rotate(event[1:3], ai))
            total.update(before)
            # Retrospective association, not a claim that a specific move caused a loss.
            if rec["result"] == [1 - ai, "flag"] and len(rec["events"]) - t <= 4:
                total["moves_before_flag_loss"] += 1
                for key in (
                    "entered_camp",
                    "left_camp",
                    "other_holds_two",
                    "provable_loss_with_defence",
                    "known_opportunity",
                    "conditional_opportunity",
                ):
                    if before[key]:
                        total[key + "_before_flag_loss"] += 1
        mem.push(event)
    return total


def stats(scores):
    return {"n": len(scores), "score": mean(scores) if scores else None}


def bound(scores):
    """One-sided Hoeffding bound, conditional on independent browser groups."""
    if not scores:
        return None
    return max(0.0, mean(scores) - math.sqrt(math.log(20) / (2 * len(scores))))


def summarize(folder, model, digest, code, *, verify=None):
    # The service does not store session or challenge IDs. Two colours at
    # the same absolute starter imply opposite initiatives, not a known pair.
    groups = defaultdict(lambda: defaultdict(list))
    audit = Counter()
    results = Counter()
    roles = [[], []]
    for path in sorted(folder.glob("*.json")):
        rec = json.loads(path.read_text())
        if type(rec.get("consent")) is not int or rec["consent"] != 1:
            continue
        if tuple(
            rec.get(k) for k in ("model", "weights", "code", "rules", "board")
        ) != (model, digest, code, RULES, BOARD):
            continue
        uid, side, first = rec.get("participant"), rec.get("side"), rec.get("first")
        if (
            not isinstance(uid, str)
            or not re.fullmatch("[0-9a-f]{32}", uid)
            or any(type(k) is not int or k not in (0, 1) for k in (side, first))
        ):
            raise ValueError("invalid browser or seats")
        score = None
        if "result" in rec:
            audit.update(review(rec))
            if verify is not None:
                audit.update(verify(rec))
            winner = rec["result"][0]
            score = 0.5 if winner == 2 else float(winner != side)
            results["draw" if winner == 2 else "win" if score else "loss"] += 1
            roles[int(side == first)].append(score)
        else:
            results["unfinished"] += 1
        groups[uid][first, side].append(score)

    paired, conservative, strict = [], [], []
    strata = 0
    for cells in groups.values():
        conservative.append(mean(x or 0.0 for cell in cells.values() for x in cell))
        matched, with_missing = [], []
        for first in {f for f, _ in cells}:
            by_side = [cells.get((first, p), []) for p in (0, 1)]
            complete = [[x for x in cell if x is not None] for cell in by_side]
            if all(complete):
                matched.append(mean(mean(cell) for cell in complete))
            # An absent counterpart gets zero. An incomplete game also gets zero.
            with_missing.append(
                mean(mean(x or 0.0 for x in cell) if cell else 0.0 for cell in by_side)
            )
        strata += len(matched)
        if matched:
            paired.append(mean(matched))
        strict.append(mean(with_missing))

    complete = roles[0] + roles[1]
    return {
        "model": model,
        "code": code,
        "weights": digest,
        "started": len(complete) + results["unfinished"],
        "completed": len(complete),
        "unfinished": results["unfinished"],
        "browsers": len(groups),
        "win": results["win"],
        "draw": results["draw"],
        "loss": results["loss"],
        "ai_first": stats(roles[0]),
        "ai_second": stats(roles[1]),
        "matched_browsers": len(paired),
        "matched_strata": strata,
        "matched_score": stats(paired)["score"],
        "browser_score": stats(conservative)["score"],
        "lower95": bound(conservative),
        "balanced_score": stats(strict)["score"],
        "balanced_lower95": bound(strict),
        "audit": audit,
    }


if __name__ == "__main__":
    from junqi.web.service import BUNDLED

    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, default=directory())
    parser.add_argument("--model", choices=BUNDLED, default="TACTIC-061")
    args = parser.parse_args()
    path = BUNDLED[args.model]
    print(
        json.dumps(
            summarize(
                args.folder,
                args.model,
                fingerprint(path, path.stat().st_mtime_ns),
                engine_version(),
            ),
            indent=2,
        )
    )
