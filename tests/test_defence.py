"""Reconstruct a railway attack using only one player's side of the board."""

from dataclasses import replace
from random import Random

import pytest
import torch

from junqi._engine import moves
from junqi.agents.inference import probabilities
from junqi.envs.game import deal, private_setup, reconstruct
from junqi.models.policy import load_actor
from junqi.search.defence import camp_prior
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard
from junqi.web.service import BUNDLED

# Each triple is a public move and its outcome, with no opponent ranks.
PREFIX = [
    (37, 38, 0),
    (29, 23, 0),
    (47, 42, 0),
    (25, 30, 1),
    (42, 36, 0),
    (30, 35, 1),
    (36, 35, 1),
    (20, 35, 3),
    (44, 48, 0),
    (27, 21, 0),
    (40, 15, 3),
    (21, 20, 0),
    (45, 20, 2),
    (20, 50, 1),
    (48, 44, 0),
    (22, 27, 0),
]


def attack(ply, side=0, mirror=False):
    own = private_setup(deal(Random(20261222), "dev", "screen", "random"), 0)

    def cell(i):
        i = i + 4 - 2 * (i % 5) if mirror else i
        return 59 - i if side else i

    events = [
        [(k % 2) ^ side, cell(i), cell(j), c, -1, -1] for k, (i, j, c) in enumerate(PREFIX[:ply])
    ]
    return reconstruct([own[cell(i)] for i in range(60)], side, side, events)


@pytest.mark.parametrize("name", ["TACTIC-007", "TACTIC-010", "TACTIC-012"])
@pytest.mark.parametrize("ply", [14, 16])
@pytest.mark.parametrize("mirror", [False, True])
def test_preempt_incursion(ply, mirror, name):
    torch.set_num_threads(1)
    v = attack(ply, mirror=mirror)
    assert attack(ply, 1, mirror) == v
    camp = v.board.index(12) - 10
    intruder = 54 if mirror else 50
    guard = Guard(v, Evidence(v.history))
    assert guard.known[intruder] == {6, 7, 8, 9}
    assert (intruder, camp) in moves(guard.possible, 1)
    model = load_actor(BUNDLED[name])
    weights = probabilities(model, v)
    i, j = v.actions[weights.index(max(weights))]
    assert j == camp
    if not mirror:
        assert i == 41
        old = probabilities(load_actor(BUNDLED["TACTIC-006"]), v)
        assert v.actions[old.index(max(old))][1] != camp
    # Even the strongest compatible officer cannot enter an occupied camp.
    for rank in guard.known[intruder]:
        b = guard.possible.copy()
        b[intruder] = -rank
        engineer = 28 if mirror else 26
        assert 1 in guard.known[engineer]
        b[engineer] = -1
        # In the original line the officer vacated the corner, allowing
        # the engineer to turn onto the bottom rail and remove the mine.
        original = b.copy()
        original[intruder], original[camp] = 0, -rank
        assert (engineer, camp + 5) in moves(original, 1)
        b[i], b[j] = 0, b[i]
        assert (intruder, camp) not in moves(b, 1)
        assert (engineer, camp + 5) not in moves(b, 1)
        assert (camp, camp + 5) not in moves(b, 0)  # Own mine is still present.
        b[camp + 5] = -1
        assert (camp, camp + 5) in moves(b, 0)


def test_camp_does_not_override_safety_or_revive_zero_weights():
    v = attack(14)
    guard = Guard(v, Evidence(v.history))
    prior = [0.001] * len(v.actions)
    prior[v.actions.index((48, 44))] = 0.7
    prior[v.actions.index((52, 46))] = 0
    assert camp_prior(v, guard, prior, {(41, 46): 1}) == prior
    updated = camp_prior(v, guard, prior, {})
    assert updated[v.actions.index((41, 46))] > 0.7
    assert updated[v.actions.index((52, 46))] == 0
    assert camp_prior(replace(v, quiet=68), guard, prior, {}) == prior
    guard.forced = {(48, 44)}
    assert camp_prior(v, guard, prior, {}) == prior


def test_defence_manifest_requires_the_pinned_weights(tmp_path):
    config = tmp_path / "defended.json"
    config.write_bytes(BUNDLED["TACTIC-007"].read_bytes())
    (tmp_path / "guarded.pt").write_bytes(b"unexpected weights")
    with pytest.raises(ValueError, match="wrong base weights"):
        load_actor(config)
