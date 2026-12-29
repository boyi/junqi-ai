"""Reserve board 72. Probe is legal but the engineer is also our last reply."""

import json
from pathlib import Path

import pytest

from junqi.agents.inference import probabilities
from junqi.envs.game import reconstruct
from junqi.models.policy import load_actor
from junqi.search.escort import strips_cover, uncovered
from junqi.search.guard import after
from junqi.search.rescue import Defence
from scripts.escort_trial import players
from scripts.mine_flip import worlds
from scripts.teach_probe import best


def example():
    raw = json.loads(Path(__file__).with_name("escort_case.json").read_text())
    assert set(raw) == {"own", "events", "first"}
    return reconstruct([0] * 30 + raw["own"], 0, raw["first"], raw["events"])


def test_only_guard_can_still_reply_until_it_leaves_for_the_probe():
    v = example()
    g = Defence(v).guard
    old, alt, j = (12, 7), (46, 52), 8
    assert old in v.actions and alt in v.actions
    staged = after(g.possible, *alt)
    assert (15, 51) not in uncovered(staged, g.known, j)
    staged[52] = 0
    assert (15, 51) in uncovered(staged, g.known, j)
    assert strips_cover(g, old, alt, j)
    # A second guard beside the flag can trade with an invading engineer.
    g.possible = g.possible.copy()
    g.possible[50] = 2
    assert not strips_cover(g, old, alt, j)


def test_guard_keeps_061_move_under_both_possible_targets():
    root = Path(__file__).parents[1] / "experiments"
    if not (root / "082.pt").exists():
        pytest.skip("requires frozen 082")
    v = example()
    a, d = players(root)
    q = load_actor(root / "082.pt")
    assert best(v, probabilities(q, v)) == (46, 52)
    baseline = probabilities(a, v)
    assert best(v, baseline) == (12, 7)
    for _, u in worlds(v, 8, 82986):
        assert probabilities(d, u) == baseline
