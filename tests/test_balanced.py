"""Audit complete hidden formations using private prefixes, including captures."""

from collections import Counter
from dataclasses import replace
import json
from pathlib import Path

import pytest
import torch

from junqi.agents.inference import probabilities
from junqi.models.informed import COUNTS
from junqi.models.policy import load_actor
from junqi.search import balanced
from junqi.search.defences import DefenceNet, sample
from junqi.search.evidence import Evidence, ORIGINS
from junqi.search.paired import PairedValue
from junqi.search.sampling import opening, token_support
from junqi.search.tree import Simulation
from junqi.web.service import BUNDLED
from scripts.confirm_candidate import prefix


CASES = json.loads(Path(__file__).with_name("relay_cases.json").read_text())


@pytest.fixture(scope="module")
def actor(tmp_path_factory):
    torch.set_num_threads(1)
    torch.manual_seed(2200)
    path = tmp_path_factory.mktemp("balanced") / "candidate.pt"
    p = torch.load(BUNDLED["TACTIC-010"], weights_only=True)
    p.update(raid=True, coverage=True, contain=True, intercept=True, confirm=True,
             paired=PairedValue().state_dict(), paired_margin=1, defences=DefenceNet().state_dict(),
             relay=True, balanced=True)
    torch.save(p, path)
    return load_actor(path)


@pytest.mark.parametrize("name", CASES)
def test_every_draw_reconstructs_the_same_private_view(actor, name):
    case = CASES[name]
    v = prefix(case)
    rev = replace(v, actions=v.actions[::-1])
    assert v == prefix(case, 1)
    e = Evidence(v.history)
    rows = actor.search.distribution(e, v.history).tolist()
    mask = token_support(e)
    assert len(e.at) < len(mask) == 25
    for tag, count in [("defence", 16), ("relay-check", 32), ("defence-check", 32)]:
        batch = balanced.assignments(v, e, rows, tag=tag, count=count)
        assert len(batch) == count
        boards = list(balanced.sample(rev, e, rows, tag=tag, count=count))
        for ranks, board in zip(batch, boards, strict=True):
            assert Counter(ranks) == Counter(dict(enumerate(COUNTS)))
            initial = opening(v)
            for t, r in zip(ORIGINS, ranks, strict=True):
                assert r in mask[t]
                initial[t] = -r
            sim = Simulation(initial, v.history)
            assert sim.decision() == v
            assert sim.game.get_global_state()[0] == board
    assert probabilities(actor, v) == pytest.approx(probabilities(actor, rev)[::-1])


def test_only_numeric_failure_falls_back_to_matching(actor, monkeypatch):
    v = prefix(CASES["handoff"])
    e = Evidence(v.history)
    rows = actor.search.distribution(e, v.history).tolist()
    assert list(balanced.sample(v, e, rows)) != list(balanced.sample(v, e, rows, tag="other"))
    with pytest.raises(ValueError, match="power of two"):
        list(balanced.sample(v, e, rows, count=0))
    with pytest.raises(ValueError, match="probability"):
        balanced.assignments(v, e, [[float("nan")] * 12] * 25)

    def fail(*args):
        raise ArithmeticError("unbalanced quotas")

    monkeypatch.setattr(balanced, "armies", fail)
    kwargs = dict(tag="relay-check", count=32)
    assert list(balanced.sample(v, e, rows, **kwargs)) == list(sample(v, e, rows, **kwargs))


def test_switch_requires_a_relay_policy(tmp_path):
    p = torch.load(BUNDLED["TACTIC-010"], weights_only=True)
    for setting in ("yes", 1, True):
        path = tmp_path / "bad.pt"
        torch.save(dict(p, balanced=setting), path)
        with pytest.raises(ValueError, match="balanced"):
            load_actor(path)
    assert not load_actor(BUNDLED["TACTIC-010"]).search.balanced
