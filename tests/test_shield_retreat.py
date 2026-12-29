"""Public-prefix regression for the 65th ply and the independent check."""

import json
from pathlib import Path
from random import Random
from unittest.mock import Mock, patch

import pytest
import torch

from junqi.envs.game import reconstruct
from junqi.models.policy import load_actor
from junqi.search.initiative import draw
from junqi.search.shield_retreat import prefer_retreat
from scripts.safe_replay import alternate
from scripts.shield_escape import selector

FIRST = (33, 5)
SECOND = (33, 10)


def view():
    r = json.loads(Path(__file__).with_name("shield_retreat.json").read_text())
    assert len(r["events"]) == 64
    return reconstruct([0] * 30 + r["own"], 0, r["first"], r["events"])


def test_only_different_quiet_moves():
    v = view()
    assert {i for i, _ in v.actions} == {33, 59}
    attack = (33, 6)
    assert v.board[6] < 0 and not v.board[5] and not v.board[10]
    stub = Mock(side_effect=AssertionError)
    assert prefer_retreat(None, v, attack, stub) == attack
    stub.assert_not_called()
    for other in [FIRST, attack]:
        assert prefer_retreat(None, v, FIRST, lambda _, other=other: other) == FIRST
    with pytest.raises(ValueError, match="illegal alternate"):
        prefer_retreat(None, v, FIRST, lambda _: (33, 33))
    with pytest.raises(ValueError, match="illegal proposal"):
        prefer_retreat(None, v, (5, 5), stub)


def test_sampling_failure_keeps_policy():
    with patch("junqi.search.shield_retreat.draw", side_effect=ArithmeticError) as mock:
        assert prefer_retreat(None, view(), FIRST, lambda _: SECOND) == FIRST
    assert mock.call_count == 1


@pytest.fixture(scope="module")
def actors():
    paths = {
        k: Path("experiments", n + ".pt")
        for k, n in (("old", "061"), ("full", "077"), ("prior", "077P"))
    }
    if not all(p.is_file() for p in paths.values()):
        pytest.skip("requires frozen 061, 077 and 077P")
    torch.set_num_threads(1)
    return {k: load_actor(p) for k, p in paths.items()}


def test_requires_confirmation(actors):
    v = view()
    search = actors["old"].search
    first = draw(search, v, "quiet077")
    with patch(
        "junqi.search.shield_retreat.draw", side_effect=[first, ArithmeticError]
    ) as mock:
        assert prefer_retreat(search, v, FIRST, lambda _: SECOND) == FIRST
    assert [c.args[-1] for c in mock.call_args_list] == ["quiet077", "quiet077-confirm"]


def test_retreat_invariant(actors):
    v = view()
    seen = set()
    for board, u in alternate(v, Random(77065)):
        assert u == v
        pick = selector(actors)
        assert pick("old", u) == pick("full", u) == pick("guard", u) == FIRST
        assert pick("escape", u) == pick("prior", u) == SECOND
        seen.add(tuple(board))
        if len(seen) == 2:
            break
    assert len(seen) == 2
