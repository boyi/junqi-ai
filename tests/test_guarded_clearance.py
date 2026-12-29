import json
from pathlib import Path

import pytest
import torch

from junqi.agents.inference import neural_prior, probabilities
from junqi.envs.game import reconstruct
from junqi.models.clearance_value import NAMES
from scripts import clearance_trial as trial
from scripts.guarded_clearance import setup, veto
from scripts.teach_probe import best

ROOT = Path(__file__).parents[1] / "experiments"


def test_veto_uses_mine_weight_and_respects_boundaries():
    def features(**kw):
        d = {"open": 0.75, "mine": 0.25, "last": 1, "isolated": 0.3125, **kw}
        return tuple(d.get(k, 0) for k in NAMES)

    assert veto(features()) == "last_engineer"
    assert veto(features(last=0)) is None
    assert veto(features(isolated=0.3124)) is None
    assert veto(features(open=0.7499, last=0)) == "interruption"
    assert veto(features(mine=1.0)) is None


@pytest.mark.parametrize(
    ("board", "reason"),
    [(150, "interruption"), (166, "last_engineer"), (307, None), (346, "blocked")],
)
def test_safety_veto_and_hidden_rank_invariance(board, reason):
    if not (ROOT / "084.pt").exists():
        pytest.skip("requires fitted 084")
    torch.set_num_threads(1)
    setup(ROOT)
    agent = trial.actors["084"]
    x = json.loads(Path(__file__).with_name("clearance_decisions.json").read_text())[
        str(board)
    ]
    v = reconstruct([0] * 30 + x["own"], 0, x["first"], x["events"])
    base = probabilities(trial.actors["061"], v)
    old = best(v, base)
    plan = agent.search.evaluate(v, old, neural_prior(agent, v))
    assert ("blocked" if plan.features is None else veto(plan.features)) == reason
    if reason:
        assert plan.selected is None and probabilities(agent, v) == base
    else:
        assert plan.selected == (30, 35)
    trial.masked("084", v, plan.selected or old, plan.target, len(v.history))
