"""Masked paired action values and independence of the rollout targets."""

from dataclasses import replace
from random import Random

import pytest
import torch

from junqi.agents.inference import probabilities
from junqi.envs.game import BOARD, RULES, bucket, deal, reconstruct
from junqi.models.policy import load_actor
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard
from junqi.search.paired import PairedValue, features, rescore, shortlist
from junqi.search.sampling import opening
from junqi.search.tree import Simulation
from junqi.training.branches import finish
from junqi.training.displaced import generate
from junqi.training.fit_paired import encode_record, examples, fit
from junqi.training.games import Table, play
from junqi.training.paired import branches, select, worlds
from junqi.training.storage import append, records
from junqi.web.service import BUNDLED
from scripts.compare_moves import finish as play_out
from scripts.paired_pooling import PooledValue, evaluate, train_both
from scripts.paired_resample import probe
from scripts.paired_transfer import summary
from scripts.verify_containment import divergence, load_pair


def position(side=0):
    own = [0] * 30 + [
        5, 1, 4, 1, 3, 6, 0, 10, 0, 10, 3, 6, 0, 4, 8,
        2, 0, 7, 0, 5, 2, 1, 3, 11, 2, 9, 7, 11, 12, 11,
    ]
    prefix = [
        (27, 32, 1), (37, 32, 3), (22, 27, 0), (30, 25, 1), (16, 21, 0),
        (25, 20, 1), (21, 20, 1), (35, 20, 2), (20, 40, 1),
    ]

    def cell(x):
        return 59 - x if side else x

    events = [
        [side ^ (1 - k % 2), cell(i), cell(j), r, -1, -1]
        for k, (i, j, r) in enumerate(prefix)
    ]
    return reconstruct(own[::-1] if side else own, side, 1 - side, events)


def checkpoint(path):
    torch.set_num_threads(1)
    data = torch.load(BUNDLED["TACTIC-010"], weights_only=True)
    data.update(raid=True, coverage=True, contain=True, intercept=True)
    torch.save(data, path)
    return data


def inputs(actor, v):
    e = Evidence(v.history)
    rows = actor.search.distribution(e, v.history).tolist()
    g = Guard(v, e)
    p = probabilities(actor, v)
    choices = shortlist(v, p, g)
    return e, rows, g, p, choices


def test_repeated_and_independent_continuations_are_paired(tmp_path):
    checkpoint(tmp_path / "base.pt")
    actor = load_actor(tmp_path / "base.pt")
    v = position()
    e, rows, _, _, choices = inputs(actor, v)
    moves = [a for a, _ in choices]
    x = features(actor, v, e, rows, choices)
    result = probe(actor, v, moves, Random(351512), 3, 9)
    assert result["original_risk"] == x[..., 1].mean(0).tolist()
    flipped = probe(actor, position(1), moves[::-1], Random(351512), 3, 9)
    for field, scores in result.items():
        assert scores == flipped[field][::-1]
        assert all(0 <= p <= 1 for p in scores)
    with pytest.raises(ValueError):
        probe(actor, v, moves, Random(0), 4, 3)
    with pytest.raises(ValueError):
        probe(actor, v, [moves[0]] * 2, Random(0), 2, 3)


def test_repeated_worlds_are_paired_legal_and_masked(tmp_path):
    checkpoint(tmp_path / "base.pt")
    a = load_actor(tmp_path / "base.pt")
    v = position()
    assert v == position(1)
    e, rows, g, p, choices = inputs(a, v)
    acts = [move for move, _ in choices]
    assert acts == [(47, 46), (47, 42)]
    boards = list(worlds(v, e, rows, Random(1), 6))
    assert len(set(map(tuple, boards))) == 6
    x = features(a, v, e, rows, choices)
    for b in boards:
        assert bucket([-r for r in b[:30][::-1]]) < 8 and b[30:] == opening(v)[30:]
        masked = Simulation(b, v.history).decision()
        assert masked == v and probabilities(a, masked) == p
        assert torch.equal(features(a, masked, e, rows, choices), x)
    sims = branches(v, acts, boards)
    assert len(sims) == 12
    scores = finish(a, sims)
    assert set(scores) <= {0, 0.5, 1}
    fast = load_actor(BUNDLED["TACTIC-004"])
    assert scores == [play_out(b, v, move, (fast, fast)) for b in boards for move in acts]
    for quiet in (24, 67, 69):
        assert shortlist(replace(v, quiet=quiet), p, g) is None
    g.forced = {acts[0]}
    assert not shortlist(v, p, g)
    g.forced.clear()
    g.danger = {53}
    assert rescore(None, 0.1, a, v, p, e, rows, g) is p


@pytest.mark.parametrize("network", [PairedValue, PooledValue])
def test_value_equivariance_and_terminal_outcomes(tmp_path, network):
    checkpoint(tmp_path / "base.pt")
    a = load_actor(tmp_path / "base.pt")
    v = position()
    e, rows, g, p, choices = inputs(a, v)
    x = features(a, v, e, rows, choices)
    net = network()
    assert x.shape == (8, 2, 16)
    torch.testing.assert_close(features(a, v, e, rows, choices[::-1]), x.flip(1))
    torch.testing.assert_close(net(x), net(x.flip(0)))
    torch.testing.assert_close(net(x), net(x.flip(1)).flip(0))
    torch.testing.assert_close(net(x), net(x[None])[0])
    x[..., -1] = 1
    x[..., -2] = torch.tensor([1, 0.5])
    torch.testing.assert_close(net(x), torch.tensor([1, 0.5]))

    def conservative(_):
        return torch.tensor([0.4, 0.45])

    assert rescore(conservative, 0.1, a, v, p, e, rows, g) is p


def test_pooling_changes_only_the_position_of_the_average():
    torch.manual_seed(11)
    x = torch.rand(12, 8, 2, 16)
    x[..., -1] = 0
    y = torch.randint(3, (12, 6, 2)).float() / 2
    split = torch.tensor([0] * 8 + [1] * 4)
    late, early = PairedValue(), PooledValue()
    early.load_state_dict(late.state_dict())
    torch.testing.assert_close(late(x[:, :1]), early(x[:, :1]))
    assert not torch.allclose(late(x), early(x))
    models = train_both(x, y, split, 13, epochs=2)
    result = evaluate(models, x, y)
    assert set(result["results"]) == {"early", "late"}
    assert all(m["n"] == len(y) for m in result["results"].values())


def test_only_the_two_selected_moves_can_swap(tmp_path):
    path = tmp_path / "base.pt"
    raw = checkpoint(path)
    paired = tmp_path / "paired.pt"
    torch.save(dict(raw, paired=PairedValue().state_dict(), paired_margin=0.1), paired)
    new, old = load_pair(paired, path, "paired")
    with pytest.raises(ValueError, match="paired value off"):
        load_pair(paired, paired, "paired")
    v = position()
    e, rows, _, before, choices = inputs(old, v)
    # Force a known contrast for this test, independent of training randomness.
    new.search.paired = lambda _: torch.tensor([0.2, 0.8])
    after = probabilities(new, v)
    assert after == pytest.approx(probabilities(new, replace(v, actions=v.actions[::-1]))[::-1])
    assert sorted(after) == pytest.approx(sorted(before))
    a, b = [move for move, _ in choices]
    assert v.actions[after.index(max(after))] == b
    assert {m for m, x, y in zip(v.actions, before, after, strict=True) if x != y} == {a, b}
    board = next(worlds(v, e, rows, Random(7), 1))
    fields = dict(initial=board, first=1, rules=RULES, board=BOARD)
    prefix = [[s, i, j, z, r, k] for s, i, j, z, _, r, k in v.history]
    first = dict(fields, game=1, players=["a", "b"], events=prefix + [[0, *b, 0, -1, -1]])
    second = dict(fields, game=2, players=["b", "a"], events=prefix + [[0, *a, 0, -1, -1]])
    result = divergence(second, first, new, old, "paired")
    assert result["moves"] == [a, b] and result["ply"] == 10 and result["worlds"] == 8
    torch.save(dict(raw, paired=PairedValue().state_dict(), paired_margin=-1), paired)
    with pytest.raises(ValueError, match="margin"):
        load_actor(paired)


def test_training_split_and_target_integrity(tmp_path):
    path = tmp_path / "base.pt"
    checkpoint(path)
    actor = load_actor(path)
    rng = Random(1234)
    r = Table(1, deal(rng, "test"), 0, ("a", "b"))
    play([r], {"a": actor, "b": actor}, rng)
    with pytest.raises(ValueError, match="training self-play"):
        select(actor, r.record(), 2, 3)
    games = tmp_path / "games.jsonl"
    generate(games, 5)
    for rec in records(games):
        proposal = select(actor, rec, 2, rec["game"])
        if proposal:
            break
    row, sims = proposal
    # Use JSON to exercise the same list and scalar types as the CLI.
    t = finish(actor, sims)
    labels = tmp_path / "labels.jsonl"
    append(labels, [dict(row, source=0, scores=[t[:2], t[2:]])])
    source = ([games], labels)
    with pytest.raises(ValueError, match="duplicate"):
        list(examples([source, source]))
    rec, row, _ = next(examples([source]))
    x, y = encode_record(actor, rec, row)
    with pytest.raises(ValueError, match="terminal scores"):
        encode_record(actor, rec, row | {"scores": [[1, 2], [1, 1]]})
    with pytest.raises(ValueError, match="frozen policy"):
        encode_record(actor, rec, row | {"actions": row["actions"][::-1]})
    changed, _ = encode_record(actor, rec, row | {"scores": [[0, 0], [1, 0]], "prior": []})
    assert torch.equal(changed, x)
    data = (x.repeat(3, 1, 1, 1), y.repeat(3, 1, 1), torch.arange(3))
    result = fit(path, data, tmp_path / "fit", epochs=2)
    assert result["worlds"] == 2 and result["held"]["multi"]["n"] == 1
    trained, control = load_pair(tmp_path / "fit/multi.pt", path, "paired")
    assert trained.search.paired is not None and control.search.paired is None
    actual = probabilities(trained, position())
    assert sum(actual) == pytest.approx(1)
    assert actual == pytest.approx(probabilities(trained, position(1)))


def test_frozen_continuations_can_disagree():
    rows = [dict(fast=[0, 1], search=[1, 0.5]), dict(fast=[0, 0], search=[1, 1])]
    run = dict(folder="example", code="same", rows=rows)
    result = summary([run])
    assert result["n"] == 2
    assert result["fast"]["mean"] == 0.5 and result["search"]["mean"] == -0.25
    with pytest.raises(ValueError, match="duplicate"):
        summary([run, run])
    with pytest.raises(ValueError, match="mixed"):
        summary([run, dict(run, folder="other", code="different")])
