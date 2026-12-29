"""The two proposals agree on B1 but a public escape is available."""

import json
from pathlib import Path
from random import Random
from unittest.mock import patch

import pytest
import torch

from junqi.envs.game import reconstruct
from junqi.models.policy import load_actor
from junqi.search.rescue import Defence
from scripts.safe_replay import alternate
from scripts.shield_fallback import certified, selector


def view():
    item = json.loads(Path(__file__).with_name("shield_fallback.json").read_text())
    assert len(item["events"]) == 101
    return reconstruct([0] * 30 + item["own"], 0, item["first"], item["events"])


def test_use_the_highest_safe_retreat():
    v = view()
    assert not Defence(v).check([(11, 5)], 2, True)
    for best in [(11, 16), (11, 17)]:
        scores = [1.0 if m == best else 0.0 for m in v.actions]
        with patch("scripts.shield_fallback.neural_prior", return_value=scores):
            assert certified(None, v, (11, 5)) == best
        assert Defence(v).check([best], 2, True)


def test_break_agreement_without_looking_at_b1():
    paths = {
        k: Path("experiments", n + ".pt")
        for k, n in (("old", "061"), ("full", "077"), ("prior", "077P"))
    }
    if not all(p.is_file() for p in paths.values()):
        pytest.skip("requires frozen 061, 077 and 077P")
    torch.set_num_threads(1)
    actors = {k: load_actor(p) for k, p in paths.items()}
    v = view()
    seen = set()
    for board, u in alternate(v, Random(77102)):
        assert u == v
        pick = selector(actors)
        assert pick("prior", u) == pick("escape", u) == (11, 5)
        assert pick("fallback", u) == (11, 17)
        seen.add(tuple(board))
        if len(seen) == 2:
            break
    assert len(seen) == 2
