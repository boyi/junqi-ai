"""Global constraints, public-prefix invariance and offline fitting for 013."""

from dataclasses import replace
import json
from pathlib import Path
from random import Random

import pytest
import torch

from junqi.agents.inference import probabilities
from junqi.models.informed import COUNTS
from junqi.models.policy import load_actor
from junqi.search.evidence import Evidence, ORIGINS
from junqi.search.joint import Joint, LAYOUTS, restrict
from junqi.search.sampling import Sampler, match, opening
from junqi.search.selfplay import generate
from junqi.search.tree import Simulation
from junqi.training.joint import targets, train
from junqi.web.service import BUNDLED
from test_clearance import position

MODEL = Path(BUNDLED["TACTIC-012"]).with_name("joint.json")


@pytest.fixture(scope="module")
def actor():
    torch.set_num_threads(1)
    return load_actor(MODEL)


@torch.no_grad()
def predict(actor, e):
    return actor.search.ranks(torch.tensor([e.features()]))[0].softmax(-1)


def test_global_support_even_if_network_underflows(actor):
    e = Evidence([])
    # Both unique officers are consumed elsewhere. Square 0 must be a mine.
    e.options[10] = e.options[12] = frozenset({8, 9})
    e.options[0] = frozenset({8, 9, 11})
    raw = predict(actor, e)
    raw[0, 10] = 0
    post = Joint(e, raw, actor.search.joint)
    brute = []
    for k, layout in enumerate(LAYOUTS):
        try:
            match(restrict(e.options, layout), ORIGINS)
        except ValueError:
            continue
        brute.append(k)
    assert len(LAYOUTS) == 168 and list(post.ids) == brute
    assert post.rows[0][10] == pytest.approx(1)
    for i, count in ((10, 3), (11, 1)):
        assert sum(row[i] for row in post.rows) == pytest.approx(count)
    assert all(sum(row) == pytest.approx(1) for row in post.rows)


def test_reflected_inputs_give_reflected_layout_probabilities(actor):
    e = Evidence([])
    raw = predict(actor, e)
    raw[0, 10], raw[0, 1] = raw[0, 1].clone(), raw[0, 10].clone()
    mirror = [i + 4 - 2 * (i % 5) for i in range(10)]
    swapped = raw.clone()
    swapped[:10] = raw[mirror]
    left, right = [Joint(e, p, actor.search.joint) for p in (raw, swapped)]
    for i, j in enumerate(mirror):
        assert left.rows[i] == pytest.approx(right.rows[j], abs=1e-6)


@pytest.mark.parametrize("mirror", [False, True])
def test_sampled_worlds_reproduce_public_history_and_clearance(actor, mirror):
    v, _, _ = position(mirror)
    assert position(mirror, 1)[0] == v
    e = Evidence(v.history)
    post = Joint(e, predict(actor, e), actor.search.joint)
    sampler = Sampler(e, post.rows)
    rng = Random(133)
    worlds = set()
    scores = probabilities(actor, v)
    for _ in range(8):
        b = opening(v)
        guessed = sampler.draw(rng, post)
        for i, rank in guessed.items():
            b[i] = -rank
            assert rank in e.options[i]
        assert [list(guessed.values()).count(r) for r in range(13)] == list(COUNTS)
        worlds.add(tuple(b))
        masked = Simulation(b, v.history).decision()
        assert masked == v and probabilities(actor, masked) == scores
    assert len(worlds) > 1
    assert probabilities(actor, replace(v, actions=v.actions[::-1]))[::-1] == pytest.approx(scores)
    assert v.actions[scores.index(max(scores))] == (7, 11 if mirror else 13)
    w, _, _ = position(mirror, extra=((7, 13, 0), (16, 15, 0)))
    after = probabilities(actor, w)
    i, j = w.actions[after.index(max(after))]
    assert w.board[i] == 1 and j == (8 if mirror else 6)


def test_fit_load_and_reject_bad_manifest(tmp_path):
    source = tmp_path / "games.jsonl"
    out = tmp_path / "model"
    generate(BUNDLED["TACTIC-004"], source, 8, 17)
    train(source, out)
    metrics = json.loads((out / "metrics.json").read_text())
    assert metrics["train"] and metrics["validation"]
    policy = out / "joint.json"
    model = load_actor(policy)
    assert model.search.coverage and model.search.intercept
    assert model.search.joint.shape == (9,)
    spec = json.loads(policy.read_text())
    for weights in [[0] * 8, [float("inf")] * 9]:
        policy.write_text(json.dumps(spec | {"joint": weights}))
        with pytest.raises(ValueError, match="coefficients"):
            load_actor(policy)
    with pytest.raises(ValueError, match="placement"):
        targets(torch.zeros((1, 25), dtype=torch.long))
    with pytest.raises(ValueError, match="new output"):
        train(source, out)
