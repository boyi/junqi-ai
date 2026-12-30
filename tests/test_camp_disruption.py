import json
from dataclasses import replace
from pathlib import Path

import pytest

from junqi.envs.game import reconstruct
from junqi.search.matched import DRAWS
from scripts import camp_disruption as study
from scripts.mine_flip import worlds

ROOT = Path(__file__).parents[1] / "experiments"


def position():
    x = json.loads(Path(__file__).with_name("camp_cases.json").read_text())["247"]
    return reconstruct([0] * 30 + x["own"], 0, x["first"], x["events"])


def test_response_sampler_rejects_unmasked_rank():
    v = position()
    board = list(v.board)
    board[5] = -9
    with pytest.raises(ValueError, match="unmasked"):
        study.predict(replace(v, board=tuple(board)), (17, 11), (50, 46), 5)


def test_counterfactuals_do_not_change_under_hidden_swaps(monkeypatch):
    if not (ROOT / "086.pt").exists():
        pytest.skip("requires frozen matched weights")
    study.setup(ROOT)
    original = study.choose

    def checked(actor, v):
        assert all(x >= 0 or x in (-12, -13) for x in v.board)
        return original(actor, v)

    monkeypatch.setattr(study, "choose", checked)
    v = position()
    args = (17, 11), (50, 46), 5
    forecast = study.predict(v, *args)
    assert len(forecast) == DRAWS * len(study.SEEDS)
    for e, phase in forecast:
        assert e[0] == 1 and e[5] == -1 and phase in range(4)
    for _, u in worlds(v, 5, 87610):
        assert u == v and study.predict(u, *args) == forecast
