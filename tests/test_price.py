"""Regression checks for masked quiet-afterstate learning and one-shot use."""

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from junqi.challenge119 import reverse
from junqi.envs.game import Memory, reconstruct, rotate
from junqi.models import price as model
from junqi.search import column, price
from scripts import price_fit, price_probe, price_rows


def example(i):
    row = json.loads(Path(__file__).with_name("column_views.json").read_text())[i]
    own = [0] * 30 + row["own"]
    old = tuple(row["old"])
    other = ((44, 34), (45, 46))[i]
    return (own, 0, row["first"], row["events"]), old, other


def frozen():
    with torch.random.fork_rng():
        torch.manual_seed(42)
        network = model.Prices().eval()
        network.scale.fill_(2)
        network.direct.normal_(std=0.05)
        network.residual.normal_(std=0.03)
        return network


@pytest.mark.parametrize("index", [0, 1])
def test_quiet_afterstate_is_the_same_as_replaying_one_move(index):
    args, old, new = example(index)
    v = reconstruct(*args)
    own, _, f, h = args
    b = reconstruct(own[::-1], 1, f ^ 1, [reverse(e) for e in h])
    rows = price.contrast(v, old, new)
    assert v == b and rows == price.contrast(b, old, new)
    assert rows[0] != rows[1]
    for a, x in zip((old, new), rows, strict=True):
        mem = Memory(own, 0, f)
        for e in [*h, [0, *a, 0, -1, -1]]:
            mem.push(e)
        assert len(x) == model.WIDTH
        assert x == price.afterstate(
            mem.board, mem.history, mem.quiet, mem.history[-2][2], len(h)
        )


def test_afterstate_rejects_an_unmasked_rank_or_an_illegal_move():
    args, old, _ = example(0)
    v = reconstruct(*args)
    revealed = list(v.board)
    revealed[33] = -7
    with pytest.raises(ValueError, match="unmasked"):
        price.features(replace(v, board=tuple(revealed)), old)
    with pytest.raises(ValueError, match="unmasked"):
        price.afterstate(revealed, v.history, v.quiet, 33, len(v.history))
    with pytest.raises(ValueError, match="quiet"):
        price.features(v, (44, 44))
    with pytest.raises(ValueError, match="quiet"):
        price.features(v, next(m for m in v.actions if v.board[m[1]] < 0))


def test_difference_heads_have_no_arm_bias_or_dependence_on_batch_order():
    args, old, new = example(1)
    pair = price.contrast(reconstruct(*args), old, new)
    net = frozen()
    weights = {k: t.tolist() for k, t in net.state_dict().items()}
    assert model.load(weights).votes(pair) == net.votes(pair)
    assert net.votes(pair[::-1]) == pytest.approx(
        [-x for x in net.votes(pair)], abs=1e-6
    )
    assert net.votes([pair[0]] * 2) == pytest.approx([0] * 3, abs=1e-6)
    with pytest.raises(ValueError, match="freeze"):
        net.train().votes(pair)
    weights["scale"][0] = 0
    with pytest.raises(ValueError, match="weights"):
        model.load(weights)


@pytest.mark.parametrize("decision", [True, False])
def test_declined_or_accepted_offer_can_only_be_made_once(monkeypatch, decision):
    args, old, new = example(1)
    own, _, f, h = args
    base = SimpleNamespace(
        actor=None, step=lambda own, seat, *_: (rotate(old, seat), column.State())
    )
    seen = []

    def predict(*a):
        seen.append(a[-2:])
        return (1, 1, 0.1 if decision else 0.03, 1)

    monkeypatch.setattr(price, "predict", predict)
    monkeypatch.setattr(column, "pick", lambda actor, v, options: new)
    agent = price.Player(base, None)
    m, z = agent.step(*args)
    assert m == (new if decision else old)
    assert z.used and z.plan is None
    assert agent.step(*args, z) == (old, z)
    assert len(seen) == 1
    assert agent.step(own[::-1], 1, f ^ 1, [reverse(e) for e in h]) == (rotate(m, 1), z)
    assert seen == [(old, new)] * 2
    with pytest.raises(ValueError, match="mode"):
        price.Player(base, None, "other")


def test_threshold_and_disagreement():
    scores = (0.02, 0.09, 0.11, -0.01)
    assert [m for m in price.MODES if price.choose(scores, m)] == ["direct", "adjusted"]
    assert not any(price.choose((0.03,) * 4, m) for m in price.MODES)
    assert all(price.choose((0.04,) * 4, m) for m in price.MODES)


def test_training_rejects_later_blocks_before_looking_at_features():
    for tag in [*price_rows.VALID, *price_rows.TEST, "unknown"]:
        with pytest.raises(ValueError, match="training"):
            price_fit.train([{"group": tag}])
    assert not set(price_rows.VALID) & set(price_rows.FIT)


def test_read_only_probe_counts_only_known_moves_and_checks_both_seats(monkeypatch):
    args, old, _ = example(0)
    own, _, f, h = args
    monkeypatch.setattr(column, "inspect", lambda *a: None)
    events = h + [[0, *old, 0, -1, -1]]
    counts, pred = price_probe.evaluate(frozen(), None, own, f, events)
    assert counts["ai_moves"] == sum(e[0] == 0 for e in events)
    assert counts["target"] >= 1
    assert len(pred["early"]) == sum(e[0] == e[3] == 0 for e in events[8:])


@pytest.mark.parametrize("index", range(5))
def test_reversals_rebuild_from_public_prefix_only(index, monkeypatch):
    from random import Random

    from junqi.search import paired_reserve
    from junqi.search.evidence import ORIGINS, Evidence
    from junqi.search.sampling import Sampler, opening
    from scripts.branch_audit import unchanged

    row = json.loads(Path(__file__).with_name("price_views.json").read_text())[index]
    own, f, h = [0] * 30 + row["own"], row["first"], row["events"]
    v = reconstruct(own, 0, f, h)
    old, new = tuple(row["old"]), tuple(row["new"])
    q = column.inspect(v, old)
    assert new in q.moves
    assert "officer_last" in price_probe.diagnose(v, old)
    assert "commander" not in price_probe.diagnose(v, old)
    sampler = Sampler(Evidence(v.history), [[1.0] * 12 for _ in ORIGINS])
    rng = Random(15809)
    worlds = []
    for _ in range(12):
        b = opening(v)
        for k, x in sampler.draw(rng).items():
            b[k] = -x
        worlds.append(b)
    assert len(set(map(tuple, worlds))) > 1
    for b in worlds:
        for args in unchanged(v, b, f, h):
            assert price.contrast(reconstruct(*args), old, new) == price.contrast(
                v, old, new
            )
    # Each simulated choice receives a masked view. Force a simple policy
    # so that this test runs even with no external model files.
    calls = []

    def move(view, ply, *_):
        assert all(x >= 0 or x in (-13, -12) for x in view.board)
        calls.append(ply)
        return view.actions[0], False

    monkeypatch.setattr(paired_reserve, "policy", lambda actor: move)
    monkeypatch.setattr(paired_reserve, "sample", lambda *args, **kw: worlds)
    base = SimpleNamespace(actor=None, base=SimpleNamespace(nets=None))
    network = frozen()
    a = price.roll(network, base, v, old, new)
    b = price.roll(network, base, v, new, old)
    assert a == pytest.approx([-x for x in b])
    assert len(a) == 12 and calls.count(1) == 48
