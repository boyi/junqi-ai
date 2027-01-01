"""Read opted-in games in place. Print only aggregate diagnostics, never records."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch

from junqi import challenge140
from junqi.challenge119 import reverse
from junqi.envs.game import Memory, reconstruct, rotate
from junqi.models import margin as model
from junqi.search import margin
from junqi.search.evidence import Evidence, combat
from junqi.search.guard import Guard
from scripts.margin_gamescore import lost
from scripts.paired_reserve_replies import volunteered


def before_capture(actor, own, f, h, v, old, target, source):
    """Retrospective attribution only. Track our piece backwards through four turns."""
    from junqi.search.pursuit import screen

    flags = set()
    if old[1] == target:
        target = old[0]
    for back in range(5):
        if back:
            if len(h) < 2:
                break
            if h[-2][0] != 0:
                raise ValueError("wrong side")
            old = tuple(h[-2][1:3])
            if old[1] == target:
                target = old[0]
            h = h[:-2]
            v = reconstruct(own, 0, f, h)
        if not 5 <= v.board[target] <= 8:
            raise ValueError("wrong tracked piece")
        label = "prior" if back else "current"
        e = Evidence(v.history)
        g = Guard(v, e)
        if not back:
            if any(j == source for i, j in v.actions):
                flags.add("can_attack")
            if any(
                j == source and all(combat(v.board[i], r) != 2 for r in g.known[j])
                for i, j in v.actions
            ):
                flags.add("can_remove")
        if v.board[old[1]]:
            continue
        full = margin.forecast(actor, v, e, g, whole=True)

        def risk(m, *, target=target, full=full, g=g):
            return margin.exposed(g, full, m, only=m[1] if m[0] == target else target)

        if not risk(old):
            continue
        flags.add(label + "_risk")
        safe = [
            m for m in v.actions if not v.board[m[1]] and m in g.allowed and not risk(m)
        ]
        if safe:
            flags.add(label + "_clear")
        if safe and screen(v, old, safe):
            flags.add(label + "_screened")
    return flags


def diagnose(base, net, own, f, h, v, old, q, reply):
    # The recorded reply and outcome only select cases and score coverage.
    # No continuation from the real game enters either player's comparison.
    moves = []
    for seat in (0, 1):
        raw = [reverse(e) for e in h] if seat else h
        m, _ = base.step(own[::-1] if seat else own, seat, f ^ seat, raw)
        moves.append(rotate(m, seat))
    if moves[0] != moves[1]:
        raise ValueError("different cold-start choices")
    g = Guard(v, Evidence(v.history))
    rows = margin.forecast(base.actor, v, Evidence(v.history), g)
    risk = margin.exposed(g, rows, old)
    alternatives = [
        m for m in v.actions if m != old and not v.board[m[1]] and m in g.allowed
    ]
    tags = {
        "same_140": moves[0] == old,
        "below_floor": risk < 1,
        "forced": bool(g.forced or g.danger or g.probes),
        "lower_risk": any(margin.exposed(g, rows, m) < risk for m in alternatives),
        "before_ninth": len(h) < 8,
        "later_accepted": bool(q)
        and margin.judge(base, net, v, q)["paired"] > model.MARGIN,
    }
    full = margin.forecast(base.actor, v, Evidence(v.history), g, whole=True)
    total = margin.exposed(g, full, old)
    tags["unpriced"] = total == 0
    tags["wide_below"] = total < 1
    tags["half_available"] = bool(
        total and any(margin.exposed(g, full, m) <= 0.5 * total for m in alternatives)
    )
    tags["unmoved"] = not v.moved[reply[1]]
    tags["outside_half"] = reply[1] < 30
    tags["moved_victim"] = reply[2] == old[1]
    return {key for key, value in tags.items() if value} | before_capture(
        base.actor, own, f, h, v, old, reply[2], reply[1]
    )


def recaptures(u, target):
    # Only ranks consistent with the observation after the human capture.
    possible = Guard(u, Evidence(u.history)).known[target]
    options = [i for i, j in u.actions if j == target]
    sure = [i for i in options if all(combat(u.board[i], r) != 2 for r in possible)]
    return {
        "can_try": bool(options),
        "certain_trade": bool(sure),
        "certain_win": any(
            all(combat(u.board[i], r) == 1 for r in possible) for i in sure
        ),
    }


@torch.no_grad()
def observe(base, net, own, first, h, *, diagnostics=False):
    a, b = Memory(own, 0, first), Memory(own[::-1], 1, first ^ 1)
    counts = Counter()
    for t, e in enumerate(h):
        if not e[0]:
            counts["moves"] += 1
            v = a.decision()
            if v != b.decision():
                raise ValueError("seats differ")
            old = tuple(e[1:3])
            q = margin.propose(base.actor, v, old)
            if q:
                counts["offers"] += 1
                if counts["offers"] == 1:
                    chosen = margin.judge(base, net, v, q)["paired"] > model.MARGIN
                    counts["chosen"] += chosen
                    counts["first_lost"] += lost(v, h[t : t + 3])
                    counts["chosen_lost"] += chosen and lost(v, h[t : t + 3])
            if diagnostics:
                # Exploratory scan of every decision, independent of the reply.
                wide = margin.propose(base.actor, v, old, whole=True)
                if wide:
                    choose = (
                        margin.judge(base, net, v, wide, whole=True)["paired"]
                        > model.MARGIN
                    )
                    counts["wide"] += 1
                    counts["wide_accept"] += choose
                    if lost(v, h[t : t + 3]):
                        counts["wide_covered"] += 1
                        counts["wide_accepted_loss"] += choose
            if not v.board[old[1]] and lost(v, h[t : t + 3]):
                counts["quiet_loss"] += 1
                counts["covered_loss"] += int(bool(q))
                if diagnostics:
                    if len(h) > t + 2:
                        after = reconstruct(own, 0, first, h[: t + 2])
                        if after != reconstruct(
                            own[::-1], 1, first ^ 1, [reverse(e) for e in h[: t + 2]]
                        ):
                            raise ValueError("different recapture")
                        counts["next_turn"] += 1
                        counts.update(recaptures(after, h[t + 1][2]))
                    counts.update(
                        diagnose(base, net, own, first, h[:t], v, old, q, h[t + 1])
                    )
        a.push(e)
        b.push(reverse(e))
    return counts


def run(weights, folder):
    torch.set_num_threads(1)
    net = model.load(json.loads(weights.read_text()))
    base = challenge140.load()[1].player
    totals = Counter()
    games = Counter()
    actual = Counter()
    for own, f, h, y in volunteered(folder, scored=True):
        counts = observe(base, net, own, f, h, diagnostics=True)
        totals.update(counts)
        games.update(k for k, n in counts.items() if n)
        actual[y] += 1
    print("actual 114", [actual[x] for x in (1, 0.5, 0)])
    for k in (
        "moves",
        "quiet_loss",
        "offers",
        "first_lost",
        "covered_loss",
        "chosen",
        "chosen_lost",
        "same_140",
        "below_floor",
        "forced",
        "lower_risk",
        "before_ninth",
        "later_accepted",
        "unmoved",
        "outside_half",
        "moved_victim",
        "wide",
        "wide_accept",
        "wide_covered",
        "wide_accepted_loss",
        "unpriced",
        "wide_below",
        "half_available",
        "next_turn",
        "can_try",
        "certain_trade",
        "certain_win",
        "can_attack",
        "can_remove",
        "current_risk",
        "current_clear",
        "current_screened",
        "prior_risk",
        "prior_clear",
        "prior_screened",
    ):
        print(k, "turns", totals[k], "games", games[k])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("weights", type=Path)
    p.add_argument("folder", type=Path)
    run(**vars(p.parse_args()))
