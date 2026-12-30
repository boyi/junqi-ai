"""Regression from 093 #173. The fixture has no opposing deployment."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from junqi._engine import extended_defence

from junqi.envs.game import reconstruct, rotate
from junqi.search.rescue import Defence
from junqi.search.siege import SiegePlayer, plan, prove
from junqi.search.tree import Simulation
from scripts.window_audit import worlds

BASE = Path(__file__).parents[1] / "experiments" / "061.pt"


def case(n=120):
    x = json.loads(Path(__file__).with_name("after_sacrifice.json").read_text())
    events = x["events"][:n]
    own = [0] * 30 + x["own"]
    return own, events, reconstruct(own, 0, 0, events)


def mirror(events):
    return [
        [
            1 - p,
            *rotate((i, j), 1),
            k,
            59 - y if y >= 0 else -1,
            59 - x if x >= 0 else -1,
        ]
        for p, i, j, k, x, y in events
    ]


def test_five_opponent_turns_identify_earlier_escape():
    _, _, v = case()
    d = Defence(v)
    old, new = (11, 17), (36, 30)
    # Both short searches were inconclusive two plies before the sacrifice.
    assert not d.check([old], 3, True)
    assert not d.check([old], 3, False)
    assert prove(v, d, old, 5, False)
    assert prove(v, d, new, 5, True)
    _, _, later = case(122)
    proof = Defence(later)
    block = (48, 53)
    assert proof.check(later.actions, 3, True) == {block}
    assert prove(later, proof, block, 4, False)


def test_exhaustion_is_neither_proof_and_invalid_requests_fail():
    _, _, v = case()
    d = Defence(v)
    args = v.board, d.masks, v.quiet
    for m in [(11, 17), (36, 30)]:
        for hold in (False, True):
            assert not extended_defence(*args, m, 5, hold, 0)
    for depth, budget in [(0, 1), (6, 100), (5, 1000001)]:
        with pytest.raises(ValueError):
            extended_defence(*args, (11, 17), depth, True, budget)
    with pytest.raises(ValueError, match="illegal"):
        extended_defence(*args, (0, 0), 4, False, 1000)
    b = list(v.board)
    b[9] = -5
    with pytest.raises(ValueError, match="unmasked"):
        plan(None, replace(v, board=tuple(b)), (11, 17))
    with pytest.raises(ValueError, match="masked"):
        extended_defence(b, d.masks, v.quiet, (11, 17), 5, False, 100)
    with pytest.raises(ValueError, match="horizon"):
        plan(None, v, (11, 17), 5)


def test_continuation_does_not_drop_a_previous_commitment(monkeypatch):
    from junqi.search import siege

    _, _, v = case()
    old, new = (11, 17), (36, 30)
    monkeypatch.setattr(
        siege, "neural_prior", lambda _, u: [float(a == new) for a in u.actions]
    )
    monkeypatch.setattr(siege, "prove", lambda v, d, m, k, h: h and m == new)
    assert plan(None, v, old) == (old, 0, 0)
    assert plan(None, v, old, 4) == (new, 3, 4)
    assert plan(None, v, new, 1) == (new, 0, 1)
    monkeypatch.setattr(siege, "prove", lambda *args: False)
    with pytest.raises(ArithmeticError, match="continuation"):
        plan(None, v, old, 3)


def test_same_public_rail_attack_on_alternative_armies():
    _, _, v = case()
    lines = [
        [
            (11, 17),
            (9, 54),
            (48, 53),
            (54, 53),
            (46, 52),
            (53, 52),
            (17, 11),
            (52, 51),
            (11, 6),
            (51, 56),
        ],
        [(36, 30), (9, 54), (11, 6), (54, 53), (6, 1)],
    ]
    seen = set()
    for _, b in worlds(v, 940012):
        seen.add(tuple(b))
        for k, line in enumerate(lines):
            s = Simulation(b, v.history)
            assert s.decision() == v
            for t, m in enumerate(line):
                s.move(rotate(m, t % 2))
            assert s.game.result() == (1 - k, "flag")
    assert len(seen) == 2


@pytest.mark.skipif(not BASE.is_file(), reason="requires frozen 061")
@pytest.mark.parametrize("side", [0, 1])
def test_real_policy_and_reply_in_both_orientations(side):
    torch.set_num_threads(1)
    player = SiegePlayer(BASE)
    own, events, _ = case()
    left = 0
    for m, reply in [((36, 30), (9, 54)), ((11, 6), (54, 53)), ((6, 1), None)]:
        actual, n = player.step(
            own[::-1] if side else own,
            side,
            side,
            mirror(events) if side else events,
            left,
        )
        assert actual == rotate(m, side)
        assert n == (left or 5) - 1
        left = n
        if reply:
            events.extend([[0, *m, 0, -1, -1], [1, *reply, 0, -1, -1]])
