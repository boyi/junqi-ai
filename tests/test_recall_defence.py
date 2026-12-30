"""A conditional flag race and a counterexample to always bringing the officer home."""

import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from junqi._engine import relays

from junqi.envs.game import reconstruct, rotate
from junqi.search import counter, recall
from junqi.search.rescue import Defence
from junqi.search.sampling import opening
from junqi.search.tree import Simulation

BASE = Path(__file__).parents[1] / "experiments" / "061.pt"
ATTACK = (54, 9)
HOME = (54, 53)


def load(name="rail_camp"):
    row = json.loads(Path(__file__).with_name(name + ".json").read_text())
    return reconstruct(row["own"], 0, row["events"][0][0], row["events"])


@pytest.fixture(scope="module")
def player():
    if not BASE.exists():
        pytest.skip("requires 061")
    torch.set_num_threads(1)
    return recall.RecallPlayer(BASE)


def test_equal_rank_stress_and_conditional_threats():
    v = load()
    cell = recall.invader(v, ATTACK)
    assert cell == 46
    d = Defence(v)
    samples = recall.survey(v, cell, d.guard.known[cell])
    count = Counter()
    hits = 0
    for _, s in samples:
        assert s.decision() == v
        board = s.game.get_global_state()[0]
        count[-board[cell]] += 1
        risk, escaped = relays(board, v.quiet, [ATTACK, HOME])
        assert not escaped
        hits += int(risk)
    assert count == dict.fromkeys((2, 3, 4, 5, 6, 7, 10), 3)
    assert 0 < hits < len(samples)
    assert not d.check([ATTACK], 3, False)


def test_unmasked_illegal_and_clock():
    v = load()
    b = list(v.board)
    b[46] = -5
    with pytest.raises(ValueError, match="unmasked"):
        recall.assess(None, replace(v, board=tuple(b)), ATTACK)
    with pytest.raises(ValueError, match="illegal"):
        recall.assess(None, v, (54, 58))
    assert recall.assess(None, replace(v, quiet=63), ATTACK) is None
    assert recall.assess(None, v, HOME) is None


def test_unknown_or_incomplete_proof_cannot_force_change(monkeypatch):
    v = load()
    monkeypatch.setattr(recall, "survey", lambda *args: [])
    assert recall.change(None, v, ATTACK) is None


def test_two_seats_and_capture_on_observed_reply(player):
    v = load()
    old, turn, estimate = recall.decide(player.actor, v)
    assert old == ATTACK and turn.move == HOME and turn.kind == "recall"
    assert estimate.attack < estimate.defence
    events = [[*e[:4], *e[5:]] for e in v.history]
    events += [[0, *HOME, 0, -1, -1], [1, 46, 52, 0, -1, -1]]
    for side in (0, 1):
        past = events
        own = opening(v)
        if side:
            own.reverse()
            past = [
                [
                    1 - p,
                    *rotate((i, j), 1),
                    k,
                    59 - y if y >= 0 else -1,
                    59 - x if x >= 0 else -1,
                ]
                for p, i, j, k, x, y in events
            ]
        a, state = player.step(own, side, past[0][0], past[:-2])
        assert a == rotate(HOME, side) and state == counter.State(2)
        a, state = player.step(own, side, past[0][0], past, state)
        assert a == rotate((53, 52), side) and state == counter.State(1)


def test_invariance_over_all_ranks(player):
    v = load()
    expected = recall.decide(player.actor, v)
    for b, _ in recall.survey(v, 46, Defence(v).guard.known[46])[::3]:
        u = Simulation(b, v.history).decision()
        assert u == v and recall.decide(player.actor, u) == expected


def test_race_can_outweigh_risk(player):
    # 095 #208. Staying home is an available option but costs the attack.
    v = load("recall_race")
    old = (50, 5)
    q = recall.assess(player.actor, v, old)
    assert 0 < q.hits < q.samples and q.attack > q.defence
    assert recall.decide(player.actor, v) == (*counter.decide(player.actor, v), None)


def test_cannot_disrupt_a_pending_interception(monkeypatch):
    v = load()
    state = counter.State(replies=(counter.Reply((2, 1, 0), (4, 3, 0), HOME),))
    baseline = (ATTACK, counter.Turn(ATTACK, counter.EMPTY, "base"))
    monkeypatch.setattr(counter, "decide", lambda *_: baseline)
    monkeypatch.setattr(recall, "change", lambda *_a, **_k: pytest.fail("override"))
    assert recall.decide(None, v, state) == (*baseline, None)


def test_only_one_refutation_is_an_ablation(monkeypatch):
    v = load()
    sparse = recall.Comparison(HOME, 1, 9, 0.4, 0.5)
    monkeypatch.setattr(recall, "assess", lambda *args: sparse)
    assert recall.change(None, v, ATTACK) is None
    assert recall.change(None, v, ATTACK, single=True) == sparse
