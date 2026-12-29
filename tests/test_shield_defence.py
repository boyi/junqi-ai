"""Only our own half and the first 62 observed events from the endgame."""

import json
from pathlib import Path
from random import Random
from unittest.mock import Mock

import pytest
import torch

from junqi.envs.game import reconstruct
from junqi.models.policy import load_actor
from junqi.search.rescue import Defence
from junqi.search.shield_defence import reconsider
from scripts.safe_replay import alternate
from scripts.shield_defence import selector

ATTACK = (15, 9)
RETREAT = (15, 21)


def view():
    item = json.loads(Path(__file__).with_name("shield_defence.json").read_text())
    assert len(item["events"]) == 62
    return reconstruct([0] * 30 + item["own"], 0, item["first"], item["events"])


def test_third_mobile_piece():
    v = view()
    assert {i for i, _ in v.actions} == {15, 51, 57}
    assert v.board[9] == -13 and not v.moved[9]
    proof = Defence(v)
    assert proof.check([ATTACK, RETREAT], 1, True) == {ATTACK, RETREAT}
    assert proof.check([ATTACK, RETREAT], 2, True) == {RETREAT}
    assert not proof.check([ATTACK], 2, False)
    baseline = Mock(return_value=RETREAT)
    assert reconsider(v, ATTACK, baseline) == RETREAT
    baseline.assert_called_once_with(v)


def test_no_speculative_fallback():
    v = view()
    assert reconsider(v, ATTACK, lambda _: (15, 7)) == ATTACK
    assert reconsider(v, ATTACK, lambda _: ATTACK) == ATTACK
    with pytest.raises(ValueError, match="illegal proposal"):
        reconsider(v, (15, 15), None)
    with pytest.raises(ValueError, match="illegal fallback"):
        reconsider(v, ATTACK, lambda _: (15, 15))


def test_preserve_safe_choices():
    v = view()
    baseline = Mock(side_effect=AssertionError)
    for m in (RETREAT, (15, 5), (51, 52)):
        assert reconsider(v, m, baseline) == m
    baseline.assert_not_called()


def test_guarded_choice_across_hidden_armies():
    paths = {"full": Path("experiments/077.pt"), "old": Path("experiments/061.pt")}
    if not all(p.is_file() for p in paths.values()):
        pytest.skip("requires frozen 061 and 077")
    torch.set_num_threads(1)
    actors = {key: load_actor(path) for key, path in paths.items()}
    v = view()
    seen = set()
    for board, u in alternate(v, Random(77063)):
        assert u == v
        pick = selector(actors)
        assert pick("full", u) == ATTACK
        assert pick("old", u) == pick("guard", u) == RETREAT
        seen.add(tuple(board))
        if len(seen) == 2:
            break
    assert len(seen) == 2
