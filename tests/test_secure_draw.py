"""The opponent can reset the clock even by attacking a mine."""

import json
from pathlib import Path
from random import Random
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from junqi.envs.game import reconstruct
from junqi.models.policy import load_actor
from junqi.search.deadline import exposed
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard
from junqi.search.secure_draw import decide, guaranteed
from junqi.search.tree import Search, Simulation
from scripts.afterstate_pairs import load
from scripts.safe_replay import alternate, invariant
from scripts.teach_probe import best


def state(name=None):
    if name:
        r = json.loads(Path(__file__).with_name("deadline_cases.json").read_text())[
            name
        ]
    else:
        r = json.loads(Path(__file__).with_name("secure_case.json").read_text())
    assert set(r) == {"own", "first", "events"}
    return reconstruct([0] * 30 + r["own"], 0, r["first"], r["events"])


def test_all_replies_after_a_certified_move():
    v = state()
    g = Guard(v, Evidence(v.history))
    assert v.quiet == 68 and g.known[3] == {12} and 12 not in g.known[1]
    safe = [m for m in v.actions if guaranteed(v, g, m)]
    assert len(safe) == 8 and (23, 24) in safe and (0, 1) not in safe
    armies = set()
    for b, u in alternate(v, Random(78093)):
        assert v == u
        armies.add(tuple(b))
        s = Simulation(b, v.history)
        s.move((23, 24))
        if s.game.is_terminal():
            assert s.game.get_rewards()[0] >= 0
            continue
        for m in s.decision().actions:
            child = Simulation(b, v.history)
            child.move((23, 24))
            child.move(m)
            assert child.prefix[-1][3] == 0 and child.game.is_terminal()
            assert child.game.get_rewards()[0] >= 0
    assert len(armies) >= 2


def test_unexposed_mobile_pieces_do_not_certify_a_draw():
    v = state("close")
    g = Guard(v, Evidence(v.history))
    assert exposed(g, (13, 18)) == 0
    assert not guaranteed(v, g, (13, 18))
    assert not any(guaranteed(v, g, m) for m in v.actions)
    old = (46, 52)
    assert decide(None, v, old, []) == old


def test_clock_limit_and_quiet_blockade():
    v = state("pass")
    assert v.quiet == 69
    g = Guard(v, Evidence(v.history))
    assert guaranteed(v, g, (20, 5))
    assert not guaranteed(v, g, (7, 6))
    v = state()
    g = Guard(v, Evidence(v.history))
    with patch("junqi.search.secure_draw.analyze") as analyze:
        analyze.return_value.can_lose = True
        assert not guaranteed(v, g, (23, 24))
        analyze.assert_called_once_with(v, (23, 24))


@pytest.mark.parametrize(("score", "hold"), [(0.40, True), (0.41, False)])
def test_optimistic_attack_estimate_may_veto_the_draw(score, hold):
    v = state()
    old = (0, 1)
    p = [float(m == (23, 24)) for m in v.actions]
    with patch("junqi.search.secure_draw.forecast") as model:
        model.return_value = {old: [(1, 0, 0), (1 - score, 0, score)]}
        assert decide(SimpleNamespace(conversion=object()), v, old, p) == (
            (23, 24) if hold else old
        )


def test_secure_draw_control_and_regression(tmp_path):
    root = Path(__file__).parents[1] / "experiments"
    base = root / "061.pt"
    if not base.exists():
        pytest.skip("requires frozen 061")
    torch.set_num_threads(1)
    with pytest.raises(ValueError, match="full 078"):
        Search(dict(load(base), secure_draw078=True))
    full = root / "078.pt"
    if not full.exists():
        pytest.skip("requires trained 078")
    with pytest.raises(ValueError, match="full 078"):
        Search(dict(load(full), secure_draw078=True, conversion_prior078=True))
    path = tmp_path / "secure.pt"
    torch.save(dict(load(full), secure_draw078=True), path)
    secure = load_actor(path)
    v = state()
    assert best(v, invariant(load_actor(full), v, Random(227))) == (0, 1)
    assert best(v, invariant(secure, v, Random(227))) == (23, 24)
    v = state("up464")
    assert best(v, invariant(secure, v, Random(228))) == (48, 43)
