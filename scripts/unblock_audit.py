"""Exercise the new exits with public reply masks and the full 135 comparison."""

from pathlib import Path

import torch

from junqi.search import mine_guard, rail_intent, unblock
from scripts import mine_guard_audit as audit
from scripts import reexposure_games as games

CASES = Path("tests/unblock_view.json")


def fixtures():
    yield from audit.fixtures(CASES)


@torch.no_grad()
def inspect(actor, v, old):
    pool = unblock.choices(v, old)
    if not pool or mine_guard.options(v, old):
        raise ValueError("not a new exit")
    move = mine_guard.choose(actor, v, pool)
    result = audit.verify(v, old, move, options=unblock.choices)
    source = v.history[-1][2]
    evidence = rail_intent.read(actor, v, source)
    decision, partial = unblock.read(actor, v)
    if decision != (evidence.accepts("belief") and evidence.accepts("search")):
        raise ValueError("different decision on full simulation")
    return dict(
        result,
        prior=evidence.prior,
        matches=evidence.search,
        move=move,
        accept=decision,
        pairs=partial.pairs,
    )


if __name__ == "__main__":
    games.ev.web.setup()
    for tag, v, old in fixtures():
        print(tag, inspect(games.ev.web.player.actor, v, old), flush=True)
