"""Wide defence search must not learn or choose from the referee's live board."""

from dataclasses import replace
import json
from pathlib import Path
from random import Random
from zlib import crc32

import pytest
import torch

from junqi._engine import raids
from junqi.agents.inference import probabilities
from junqi.models.policy import encode, load_actor
from junqi.search.defences import (
    DRAWS, WIDTH, DefenceNet, danger, features, options, recommendation, rescore, sample,
)
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard
from junqi.search.paired import PairedValue
from junqi.search.sampling import Sampler, opening
from junqi.search.tree import Simulation
from junqi.training.defences import explore, proposal, select
from junqi.training.fit_defences import dataset, fit, loss
from junqi.web.service import BUNDLED
from scripts.confirm_candidate import prefix


CASES = json.loads(Path(__file__).with_name("defence_cases.json").read_text())


@pytest.fixture(scope="module")
def actor():
    torch.set_num_threads(1)
    return load_actor(BUNDLED["TACTIC-012"])


def inputs(actor, name="prevent"):
    case = CASES[name]
    v = prefix(case)
    assert v == prefix(case, 1)
    e = Evidence(v.history)
    rows = actor.search.distribution(e, v.history).tolist()
    return v, e, rows


@pytest.mark.parametrize("name", CASES)
def test_armies_and_action_features_use_only_the_masked_prefix(actor, name):
    v, e, rows = inputs(actor, name)
    boards = list(sample(v, e, rows))
    assert len(boards) == DRAWS
    rev = replace(v, actions=v.actions[::-1])
    assert boards == list(sample(rev, e, rows))
    assert boards != list(sample(v, e, rows, tag="defence-check"))
    sampler = Sampler(e, rows)
    rng = Random(crc32(str((v.board, v.history, "defence")).encode()))
    for expected in boards:
        start = opening(v)
        for t, r in sampler.draw(rng).items():
            start[t] = -r
        sim = Simulation(start, v.history)
        assert sim.decision() == v
        assert sim.game.get_global_state()[0] == expected

    moves = options(v, Guard(v, e), set())
    assert set(map(tuple, CASES[name]["moves"])) <= set(moves)
    counts = danger(v, boards, moves)
    assert counts == [sum(raids(b, v.quiet, [m])[0] for b in boards) for m in moves]
    prior = actor(encode([v], informed=True)).softmax(1)[0].tolist()
    x = features(actor.search.value, v, moves, prior, boards, counts)
    y = features(actor.search.value, rev, moves[::-1], prior[::-1], boards, counts[::-1])
    assert x.shape == (len(moves), WIDTH)
    torch.testing.assert_close(x, y.flip(0))
    torch.testing.assert_close(x[:, -5:].sum(1), torch.ones(len(moves)))


def test_zero_weight_defence_is_competitive_but_cannot_bypass_guards(actor, monkeypatch):
    v, e, rows = inputs(actor)
    g = Guard(v, e)
    original, new = map(tuple, CASES["prevent"]["moves"])
    assert new in options(v, g, set())
    assert new not in options(v, g, {new})
    assert not options(replace(v, quiet=24), g, set())
    before = [float(m == original) for m in v.actions]
    response = dict(moves=[original, new], accept=False)
    monkeypatch.setattr("junqi.search.defences.evaluate", lambda *args: response)
    args = (None, None, v, before, before, e, rows, g, set())
    assert rescore(*args) is before
    response["accept"] = True
    after = rescore(*args)
    assert after[v.actions.index(new)] == 1 and before[v.actions.index(new)] == 0
    assert sorted(after) == sorted(before)
    g.forced = {original}
    assert rescore(*args) is before
    g.forced, g.danger = set(), {original[1]}
    assert not options(v, g, set())


def test_both_risks_must_drop_and_only_returns_rank_survivors():
    x = torch.zeros((5, WIDTH))
    x[:, 0] = torch.tensor([0.5, 0.5, 0.25, 0.0, 0.1])
    outputs = torch.tensor([[0.2, 0.3], [0.9, 0.0], [0.8, 0.4], [0.3, 0.1], [0.6, 0.2]])
    assert recommendation(lambda _: outputs, x, 0) == pytest.approx((4, 0.4, 0.1))
    assert recommendation(lambda _: outputs, x, 3) is None


def test_offline_selection_does_not_reuse_teacher_moves_or_results(actor):
    v, e, rows = inputs(actor)
    # Each completed army produces the identical private observation. Only
    # the independent, shared formation draws enter proposal and features.
    views = []
    for seed in (2, 3):
        start = opening(v)
        for t, r in Sampler(e, rows).draw(Random(seed)).items():
            start[t] = -r
        views.append(Simulation(start, v.history).decision())
    assert views == [v, v]
    result = proposal(actor, views[0], Random(42))
    assert result is not None and result == proposal(actor, views[1], Random(42))
    # The teacher refuses a record outside the training formation bucket.
    from junqi.envs.game import deal

    with pytest.raises(ValueError, match="training"):
        select(actor, dict(initial=deal(Random(7), "test"), players=["a", "b"]), 42)


def test_learning_is_masked_and_keeps_exploratory_labels(tmp_path):
    torch.manual_seed(20)
    torch.set_num_threads(1)
    x = torch.rand(2, 8, WIDTH)
    x[:, 7, 4] = 1
    ids = explore(x[0], Random(7))
    assert len(set(ids)) == 6 and ids[0] == 7 and int(x[0, :, 0].argmin()) in ids
    net = DefenceNet()
    mask = torch.ones((2, 8), dtype=torch.bool)
    mask[0, 2:] = False
    y = torch.rand(2, 8, 2)
    estimate = net(x)
    errors = [loss(estimate[i:i+1, :n], y[i:i+1, :n], mask[i:i+1, :n])
              for i, n in enumerate([2, 8])]
    torch.testing.assert_close(loss(estimate, y, mask), sum(errors) / 2)

    path = tmp_path / "labels.jsonl"
    records = [dict(source=0, game=n, x=x[0, :2].tolist(), actions=[[1, 2], [3, 4]],
                    scores=[1, 0], raids=[False, True]) for n in [1, 8]]
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    base = tmp_path / "base.pt"
    payload = torch.load(BUNDLED["TACTIC-010"], weights_only=True)
    payload.update(coverage=True, contain=True, raid=True, intercept=True, confirm=True,
                   paired=PairedValue().state_dict(), paired_margin=0.025)
    torch.save(payload, base)
    out = tmp_path / "fit"
    held = tmp_path / "held.jsonl"
    held.write_text(json.dumps(dict(records[0], game=42)) + "\n")
    fit(base, path, held, out, [20])
    new, old = load_actor(out / "20.pt"), load_actor(base)
    assert new.search.defences is not None and old.search.defences is None
    v, _, _ = inputs(new)
    assert probabilities(new, v) == pytest.approx(
        probabilities(new, replace(v, actions=v.actions[::-1]))[::-1]
    )
    torch.save(dict(payload, confirm=False, defences=net.state_dict()), base)
    with pytest.raises(ValueError, match="confirmed"):
        load_actor(base)
    path.write_text(path.read_text() * 2)
    with pytest.raises(ValueError, match="duplicate"):
        dataset(path)
