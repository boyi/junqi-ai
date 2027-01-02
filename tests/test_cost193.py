"""Regression positions from generated games, with no stored enemy ranks."""

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from junqi import challenge119
from junqi.envs.game import bucket, private_setup, reconstruct
from junqi.models.flag_signal import draws
from junqi.search.advance140 import State
from scripts import cost193, cross193, fresh192, gate193, observed193, report193
from scripts.branch_audit import unchanged

FIXTURES = json.loads(Path(__file__).with_name("public192.json").read_text())


def case(i):
    b, f = list(fresh192.openings())[i - 1][2:]
    row = FIXTURES[str(i)]
    h, old = row["events"], tuple(row["move"])
    return b, f, h, reconstruct(private_setup(b, 0), 0, f, h), old


def test_opposing_armies_and_initiative_are_fully_crossed():
    items = list(cross193.schedule())
    assert len(items) == 96
    for i in range(24):
        block = items[4 * i : 4 * i + 4]
        me, other = cross193.PAIRS[i % 3]
        b = block[0][2]
        assert block == [
            (i, me, b, 0),
            (i, me, b, 1),
            (i, other, fresh192.games.flip(b), 0),
            (i, other, fresh192.games.flip(b), 1),
        ]
        assert all(bucket(r[2][30:]) == 9 for r in block)


def test_single_wrong_pair_must_not_erase_either_advantage():
    def p(gain):
        return cost193.Panel(1, 0, gain)

    assert not cost193.robust((p(5),))
    assert not cost193.robust((p(4), p(2)))
    assert cost193.accepts((p(4), p(2)))
    assert not cost193.accepts((p(-1), p(12)))
    assert cost193.robust((p(2.5), p(3)))
    assert not cost193.robust((p(2.5), cost193.Panel(4, 3, -2)))


@pytest.mark.parametrize("i,selected", [(9, False), (22, True)])
def test_quotes_from_masked_input_only(i, selected):
    root = Path(__file__).resolve().parents[1]
    if not all((root / name).is_file() for name in challenge119.FILES):
        pytest.skip("requires frozen weights")
    torch.set_num_threads(1)
    fresh192.games.ev.web.setup()
    model = fresh192.games.ev.web.player.actor
    b, f, h, v, old = case(i)
    expected = cost193.assess(model, v, old)
    assert expected and cost193.robust(expected[1]) == selected
    for army in (b, *draws(v, 1, 19310)):
        for args in unchanged(v, army, f, h):
            assert cost193.assess(model, reconstruct(*args), old) == expected
    exposed = list(v.board)
    exposed[exposed.index(-13)] = -1
    with pytest.raises(ValueError, match="unmasked"):
        cost193.assess(model, replace(v, board=tuple(exposed)), old)


@pytest.mark.parametrize("take", [True, False])
def test_match_local_state_and_continuation(monkeypatch, take):
    b, f, h, v, old = case(22)
    own = private_setup(b, 0)
    current = State(warned=True, early=True)
    calls = []

    def proposal(*args):
        calls.append(1)
        return (48, 44), (cost193.Panel(2, 1, 2),) * 2

    base = SimpleNamespace(actor=None, step=lambda *args: (old, current))
    monkeypatch.setattr(
        gate193.relay_trial, "Record", lambda _: SimpleNamespace(player=base)
    )
    monkeypatch.setattr(cost193, "assess", proposal)
    player = gate193.Player(accept=lambda _: take)
    a, post = player.step(own, 0, f, h)
    if take:
        assert (
            a == (48, 44)
            and post.move == a
            and post.root == v
            and post.base == current
            and post.depth == 2
        )
    else:
        assert a == old and post is current
    assert player.step(own, 0, f, h) == (old, current)
    assert len(calls) == 1
    gate193.Player().step(own, 0, f, h)
    assert len(calls) == 2


def test_clearance_observer_reports_only_counts():
    b, f, h, v, old = case(22)
    events = h + [[0, *old, 0, -1, -1], [1, 5, 53, 1, -1, -1], [0, 48, 53, 1, -1, -1]]
    counters = observed193.summarize([(b, f, events)])
    assert all(type(value) is int for value in counters.values())
    assert counters["cleared"] == 1 and counters["recaptured"] == 1
    assert counters["after_relay_warning"] == 1
    assert observed193.threat(v, old)[-1]


def test_missing_decision_is_a_control_and_fabricated_change_is_rejected():
    row = {"score": 0.5, "events": []}
    offer = {"game": 1, "entries": [], "before": 0.5, "score": 0.5}
    job = 1, row, offer
    assert report193.scored(job, {"game": 1}) == ([0.5] * 4, [])
    with pytest.raises(ValueError, match="unexpected decision"):
        report193.scored(job, {"game": 1, "quote": {}})


def test_exchange_matches_the_starting_army_and_rejects_different_games():
    rows = [
        {"board": b, "first": f, "score": y, "events": []}
        for (_, _, b, f), y in zip(
            list(cross193.schedule())[:4], [1, 0.5, 0.5, 0], strict=True
        )
    ]
    assert list(report193.exchange(rows)) == [(True, 0), (True, 0)]
    with pytest.raises(ValueError, match="incomplete block"):
        list(report193.exchange(rows[:-1]))
    rows[3]["score"] = 1
    with pytest.raises(ValueError, match="inconsistent score"):
        list(report193.exchange(rows))
    rows[3]["first"] ^= 1
    with pytest.raises(ValueError, match="first army"):
        list(report193.exchange(rows))


def test_aggregate_rejects_unmatched_scores_or_impossible_gains(monkeypatch):
    old, new = [45, 10], [45, 30]
    job = 1, {"events": [[0, *old]], "score": 0}, {"entries": [0], "score": 1}
    monkeypatch.setattr(report193.once192, "validate", lambda *args: [[0, *new]])
    p = {"engineers": 2, "gain_if_true": 1, "gain_if_false": 2}
    q = {"ply": 0, "old": old, "new": new, "panels": [p, p]}
    r = {"game": 1, "quote": q, "score": 1}
    assert report193.scored(job, r)[0] == [0, 1, 1, 1]
    with pytest.raises(ValueError, match="inconsistent score"):
        report193.scored(job, dict(r, score=0))
    p["gain_if_true"] = 3
    with pytest.raises(ValueError, match="invalid paired gains"):
        report193.scored(job, r)
