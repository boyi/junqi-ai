"""The bomb on J2 protects the approach to the L2 flag in a synthetic game."""

import json
from pathlib import Path

import pytest
import torch

from junqi.envs.game import reconstruct, rotate
from junqi.search.after_score import ValuePlayer, options
from junqi.search.held import HeldPlayer, allowed
from junqi.search.protected import capture_safe
from junqi.search.rescue import Defence
from junqi.search.tree import Simulation
from scripts.held_trial import compare
from scripts.window_audit import worlds

DIR = Path(__file__).parents[1] / "experiments"
BASE = DIR / "061.pt"
WEIGHTS = DIR / "093.pt"


def camp():
    x = json.loads(Path(__file__).with_name("after_camp.json").read_text())
    events = x["events"]
    own = [0] * 30 + x["own"]
    return (
        own,
        events,
        reconstruct(own, 0, events[0][0], events),
        tuple(x["old"]),
        tuple(x["attack"]),
    )


def test_camp_trade_lacks_third_reply_defence():
    _, _, v, old, bomb = camp()
    assert bomb in options(v, old) and capture_safe(v, bomb)
    proof = Defence(v)
    assert proof.guard.known[42] == {7, 8}
    assert proof.check([bomb], 2, True)
    assert not proof.check([bomb], 3, False)
    assert not allowed(v, bomb, [[0.01, 0.99]] * 3)
    for _, initial in worlds(v, 930029):
        u = Simulation(initial, v.history).decision()
        assert u == v and not allowed(u, bomb, None)


def test_held_comparison_rejects_non_093_archives():
    with pytest.raises(ValueError, match="093"):
        compare(({"key": [2]}, {"key": [2], "policy": "092", "games": []}))
    with pytest.raises(ValueError, match="policy"):
        compare(
            ({"key": [2]}, {"key": [2], "policy": "093", "games": [{"mode": "secure"}]})
        )


@pytest.mark.skipif(
    not BASE.is_file() or not WEIGHTS.is_file(),
    reason="requires frozen 061 and 093 weights",
)
def test_paired_trade_veto_in_both_seats():
    torch.set_num_threads(1)
    own, events, _, old, bomb = camp()
    first = events[0][0]
    other = [
        [
            1 - p,
            *rotate((i, j), 1),
            k,
            59 - y if y >= 0 else -1,
            59 - x if x >= 0 else -1,
        ]
        for p, i, j, k, x, y in events
    ]
    for player, move in [
        (ValuePlayer(BASE, WEIGHTS), bomb),
        (HeldPlayer(BASE, WEIGHTS), old),
    ]:
        assert player.choose(own, 0, first, events) == move
        assert player.choose(own[::-1], 1, 1 - first, other) == rotate(move, 1)


@pytest.mark.parametrize(("ply", "count"), [(63, 16), (123, 40)])
def test_only_defence_may_expose_a_piece(ply, count):
    from scripts.defensive_trades import explain

    case = json.loads(Path(__file__).with_name("after_sacrifice.json").read_text())
    events = case["events"][: ply - 1]
    own = [0] * 30 + case["own"]
    m = tuple(case["old"] if ply == 123 else case["events"][ply - 1][1:3])
    v = reconstruct(own, 0, events[0][0], events)
    assert len(v.actions) == count and explain(v, m) == "only_defence_3"
    proof = Defence(v)
    assert m in proof.guard.hangs
    assert proof.check(v.actions, 3, False) == set(v.actions) - {m}
    assert proof.check(v.actions, 3, True) == {m}
    if ply == 123:
        # K5 can take on K4. Even a race to the known flag now loses.
        branch = [*events, [0, *m, 0, -1, -1], [1, 54, 53, 1, -1, -1]]
        u = reconstruct(own, 0, events[0][0], branch)
        assert len(u.actions) == 34
        assert Defence(u).check(u.actions, 3, False) == set(u.actions)
