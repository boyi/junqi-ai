"""Opening behavior archive for persistent, independently updated policies."""

from math import exp
from random import Random
from statistics import median

import torch

from junqi._engine import Game
from junqi.models.informed import PRIOR
from junqi.training.storage import records


def behavior(games):
    attacks = probes = bombs = survivors = n = 0
    for r in games:
        side = r["players"].index("current")
        game = Game(r["initial"], r["first"])
        # Count only first contact. A failed attack also marks the target.
        contacted = set()
        for player, src, dst, *_ in r["events"][:20]:
            board = game.get_global_state()[0]
            if player == side and board[dst]:
                attacks += 1
                probes += int(abs(board[src]) <= 3 and dst not in contacted)
                bombs += int(abs(board[src]) == 10)
            contacted.add(dst)
            game.step((src, dst))
        survivors += game.get_global_state()[0].count(1 if side == 0 else -1)
        n += 1
    if not n:
        raise ValueError("empty behavior sample")
    return [v / n for v in (attacks, probes, bombs, survivors)]


def temperature(g):
    return max(0.01, 0.08 * 0.5 ** (g - 1))


def accept(delta, temp, rng):
    return delta >= 0 or rng.random() < exp(delta / temp)


def archive_step(root, rows, archive, cuts, seed, generation):
    features = {
        r["path"]: behavior(records((root / r["path"]).with_suffix(".jsonl"))) for r in rows
    }
    if cuts is None:
        cuts = [
            median(col) for col in zip(*(features[r["path"]] for r in rows if r["arm"] == "rl"))
        ]
    rng = Random(seed + 300000 + generation)
    accepted = []
    cells = {}
    for r in rows:
        path = r["path"]
        key = tuple(int(x >= y) for x, y in zip(features[path], cuts, strict=True))
        cells[path] = list(key)
        if r["arm"] == "evo":
            old = archive.get(key)
            if old is None or accept(r["score"] - old["score"], temperature(generation), rng):
                archive[key] = r
                accepted.append(path)
    return dict(
        cuts=cuts,
        features=features,
        cells=cells,
        accepted=accepted,
        temperature=temperature(generation),
    )


def explore(state, donor, seed):
    # Transfer only part of the tactical prior. Preserve all learned hidden units.
    prior = state["actor"]["prior"]
    other = donor["actor"]["prior"]
    rng = Random(seed + 400000)
    keys = list(PRIOR)
    with torch.no_grad():
        for name in (
            "attack",
            "force",
            "engineer",
            "mine_risk",
            "remove",
            "survive",
            "camp",
        ):
            j = keys.index(name)
            prior[j] = (0.8 * prior[j] + 0.2 * other[j] + rng.uniform(-0.32, 0.32)).clamp(
                PRIOR[name] - 2, PRIOR[name] + 2
            )
    return state
