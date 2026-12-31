"""Regressions use a private setup and the prefix before the decision only."""

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from junqi._engine import moves

from junqi.envs.game import reconstruct
from junqi.models.policy import load_actor
from junqi.models.survivor import Survivor, encode, forecast, restore, victim
from junqi.search import counter, sequence
from junqi.search.evidence import Evidence
from junqi.search.tree import Simulation
from scripts.recall_trial import verify
from scripts.sequence_audit import streaks

BASE = Path(__file__).parents[1] / "experiments" / "061.pt"
needs_base = pytest.mark.skipif(not BASE.exists(), reason="requires 061")


def case(n):
    r = json.loads(Path(__file__).with_name("sequence_views.json").read_text())[str(n)]
    return reconstruct(r["own"], 0, r["events"][0][0], r["events"]), tuple(r["old"])


def test_follow_survivor_across_a_step_not_a_dead_or_unrelated_piece():
    v, _ = case(70)
    assert victim(v.history) == (39, 3, True)
    failed = v.history[-2]
    assert victim([failed, (1, 20, 21, 0, 0, -1, -1)]) == (34, 3, True)
    assert victim([failed, (1, 34, 39, 3, 8, -1, -1)]) is None
    assert victim([failed, (1, 34, 39, 1, 7, -1, -1)]) == (39, 7, False)
    assert victim([]) is None
    with pytest.raises(ValueError, match="expected"):
        victim([failed])


def test_reject_illegal_and_unmasked_input():
    v, m = case(87)
    board = list(v.board)
    board[m[1]] = -9
    with pytest.raises(ValueError, match="unmasked"):
        sequence.assess(None, (), replace(v, board=tuple(board)), m)
    with pytest.raises(ValueError, match="illegal"):
        sequence.assess(None, (), v, (2, 58))


def test_zero_probability_for_impossible_ranks_after_restoration():
    x = torch.zeros(2, 56)
    x[0, 6:8] = 1
    x[1, 2:4] = 1
    x[:, 8:16] = 1 / 8
    p = forecast(restore([Survivor().state_dict()]), x)
    assert (p[x[:, :8] == 0] == 0).all()
    torch.testing.assert_close(p.sum(1), torch.ones(2))
    with pytest.raises(ValueError, match="empty"):
        restore([])


@pytest.mark.parametrize(
    "early,late,stress",
    [(0.0, 0.4, 0.1), (0.4, 0.0, 0.1), (0.4, 0.1, 0.0), (0.1, 0.3, -0.2)],
)
def test_require_consistent_evidence(monkeypatch, early, late, stress):
    q = sequence.Choice((1, 2), "wait", 0.9, (7, 8), (0.1, 0.2), early, late, stress)
    monkeypatch.setattr(sequence, "assess", lambda *args, **kw: q)
    assert sequence.change(None, (), None, None) is None
    assert sequence.change(None, (), None, None, unfiltered=True) == q


@needs_base
def test_fixed_ranks_and_replayed_views_are_independent_of_hidden_board():
    actor = load_actor(BASE)
    torch.set_num_threads(1)
    v, m = case(87)
    x = encode(actor, v, m)
    assert len(x) == 56
    ranks = tuple(r for r, ok in enumerate(x[:8], 2) if ok)
    assert ranks == (4, 5, 6, 7, 8, 9)
    origin = Evidence(v.history).at[m[1]]
    boards = sequence.hypotheses(actor, v, m[1], ranks)
    assert len(boards) == 3 * len(ranks)
    for i, b in enumerate(boards):
        assert b[origin] == -ranks[i // 3]
        assert Simulation(b, v.history).decision() == v
    verify(v, None, x, policy=lambda u, _: encode(actor, u, m))


@needs_base
def test_do_not_override_prior_defence_or_use_incomplete_panel(monkeypatch):
    v, m = case(69)
    torch.set_num_threads(1)
    actor = load_actor(BASE)
    monkeypatch.setattr(sequence, "hypotheses", lambda *args: [])
    assert (
        sequence.compare(actor, v, m, ((39, 38), "wait"), (5, 6, 7, 8), [0.125] * 8)
        is None
    )
    monkeypatch.setattr(
        sequence, "change", lambda *args, **kw: pytest.fail("overrode defence")
    )
    state = counter.State(2)
    ref, q, choice = sequence.decide(actor, (), v, state)
    assert ref == q and choice is None


@pytest.mark.parametrize(
    ("reserve", "holds"), [(0, False), (7, False), (8, True), (10, True)]
)
def test_quiet_relocation_requires_cover_against_the_strongest_attacker(reserve, holds):
    board = [0] * 60
    board[39], board[49], board[54] = -13, 6, reserve
    v = SimpleNamespace(board=tuple(board), actions=moves(board, 0), quiet=0)
    assert sequence.covered(v, (49, 39), (49, 44), {39: {7, 8}}) is holds
    assert sequence.covered(v, (49, 39), (49, 44), {39: {1, 4, 6, 10}})
    with pytest.raises(ValueError, match="quiet"):
        sequence.covered(v, (49, 39), (49, 39), {39: {7, 8}})


def test_second_piece_must_not_leave_the_original_attacker_stranded():
    board = [0] * 60
    board[39], board[49], board[42] = -13, 6, 4
    v = SimpleNamespace(board=tuple(board), actions=moves(board, 0), quiet=0)
    assert not sequence.covered(v, (49, 39), (42, 46), {39: {7, 8}})
    assert sequence.covered(v, (49, 39), (42, 46), {39: {4, 5}})


def test_ranked_loss_requires_a_meaningful_removal_gain():
    v, _ = case(87)
    cost = (0, 0.4, 0.17, 0.2, 0.25, 0.29, 0.43, 0.52, 0.69, 1.16, 0.34, 1.09)
    low = [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    high = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    assert sequence.alternatives(v, (49, 44), low, cost) == ([], False)
    upgrades, pause = sequence.alternatives(v, (49, 44), high, cost)
    assert pause and upgrades[0][1] == (38, 44)


def test_public_identity_follows_relocation_but_not_a_replacement():
    def event(p, i, j, k):
        return [p, i, j, k, -1, -1]

    a = event(0, 34, 29, 2)
    b = event(1, 29, 34, 0)
    c = event(0, 39, 34, 2)
    assert streaks([a, b, c]) == {
        "double_loss": 1,
        "repeat_attack": 1,
        "failed_reply": 1,
    }
    assert not streaks([a, event(1, 24, 34, 0), c])
    assert not streaks([a, event(1, 29, 39, 3), event(0, 30, 25, 2)])
    assert streaks([event(1, 29, 34, 1), event(0, 38, 33, 0), event(1, 34, 39, 1)]) == {
        "double_loss": 1
    }
    assert not streaks([a, b, event(0, 38, 33, 0), event(1, 34, 39, 1)])


def test_stress_keeps_the_same_view_and_uses_fresh_layouts():
    from random import Random

    from scripts.sequence_stress import panel

    v, m = case(87)
    used = set()
    a = list(panel(v, m[1], (7, 9), Random(31), used, 2))
    b = list(panel(v, m[1], (7, 9), Random(31), used, 2))
    assert len(used) == 8
    assert [rank for rank, _ in a + b] == [7, 7, 9, 9] * 2
    for rank, board in a + b:
        s = Simulation(board, v.history)
        assert s.decision() == v
        assert s.game.get_global_state()[0][m[1]] == -rank


def test_stress_input_rejects_an_opposing_setup():
    from scripts.sequence_stress import jobs

    v, _ = case(87)
    with pytest.raises(ValueError, match="masked"):
        list(jobs([{"n": 1, "mode": "sequence", "own": v.board, "events": []}], 0))
