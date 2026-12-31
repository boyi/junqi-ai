"""Independent referee for the G5 retreat, including all feasible live armies."""

from collections import Counter

import torch
from junqi._engine import Game

from junqi.challenge114 import FILES, ROOT, load
from junqi.envs.game import rotate
from junqi.search.flag_probe import ProbePlayer
from junqi.search.last_contact import MobilePlayer
from junqi.search.sampling import opening
from scripts.breakthrough_audit import armies, cases

FIXTURES = ROOT / "tests/last_contact_views.json"


def decide(player, v, side):
    own = opening(v)
    history = []
    for p, i, j, o, _, x, y in v.history:
        if side:
            x, y = [59 - z if z >= 0 else -1 for z in (y, x)]
        history.append((p ^ side, *rotate((i, j), side), o, x, y))
    move, _ = player.step(own[::-1] if side else own, side, history[0][0], history)
    return rotate(move, side)


def replies(board, move, side):
    b = [-r for r in reversed(board)] if side else board
    game = Game.position(b, side)
    game.step(rotate(move, side))
    if game.is_terminal():
        raise ValueError("unexpected first-move terminal")
    after = game.get_global_state()[0]
    result = {}
    for reply in game.get_legal_actions():
        branch = Game.position(after, 1 - side)
        branch.step(reply)
        result[rotate(reply, side)] = (
            branch.is_terminal() and branch.get_rewards()[side] == -1
        )
    return result


def audit(v, old, new):
    # Game.position resets the quiet clock. Ignore it only when even two
    # quiet moves cannot reach the deadline.
    if v.quiet + 2 >= 70 or old not in v.actions or new not in v.actions:
        raise ValueError("unsupported position")
    stats = Counter()
    for board in armies(v):
        stats["armies"] += 1
        for tag, m in (("old", old), ("new", new)):
            outcomes = replies(board, m, 0)
            if not outcomes or replies(board, m, 1) != outcomes:
                raise ValueError("rotation changed available replies")
            stats[tag + "_exposed"] += int(any(outcomes.values()))
            stats[tag + "_replies"] += len(outcomes)
            stats[tag + "_losing"] += sum(outcomes.values())
    if not stats["armies"]:
        raise ValueError("no live assignments")
    return stats


if __name__ == "__main__":
    torch.set_num_threads(1)
    load()
    view, original = next(cases(FIXTURES))
    base = ProbePlayer(*(ROOT / n for n in FILES))
    player = MobilePlayer(*(ROOT / n for n in FILES))
    alternative = decide(player, view, 0)
    if any(
        decide(base, view, p) != original or decide(player, view, p) != alternative
        for p in (0, 1)
    ):
        raise ValueError("unexpected opening decisions")
    print(original, alternative, audit(view, original, alternative))
