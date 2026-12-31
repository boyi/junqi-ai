"""Public continuation fixtures. The opponent's army is never stored."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from junqi.envs.game import reconstruct
from junqi.search import intruder, tempo
from junqi.search.evidence import Evidence
from scripts import deferred_stress
from scripts.check_draws import choose
from scripts.recall_trial import verify


def case(n):
    path = Path(__file__).with_name("tempo_views.json")
    row = json.loads(path.read_text())[str(n)]
    own = [0] * 30 + row["own"]
    events = row["events"]
    v = reconstruct(own, 0, events[0][0], events)
    return own, events, v, tuple(row["guard"]), tuple(row["deferred"])


@pytest.fixture(scope="module")
def player():
    path = Path(__file__).resolve().parents[1] / "junqi/web/tactic061.pt"
    if not path.exists():
        pytest.skip("requires local 061 weights")
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        yield tempo.TempoPlayer(path)
    finally:
        torch.set_num_threads(previous)


@pytest.mark.parametrize("case_id", [804, 979, 1071])
def test_return_only_after_cover_and_two_safe_panels(player, case_id):
    own, events, v, current, alt = case(case_id)
    first = events[0][0]
    move, pending = player.step(own, 0, first, events[:-2])
    assert move == tuple(events[-2][1:3])
    assert pending.deferred == alt
    actor = player.actor
    old = choose(actor, v)
    assert intruder.decide(actor, v, old, pending.cover).move == current

    def policy(view, state):
        return tempo.decide(actor, view, choose(actor, view), state)

    result = policy(v, pending)
    verify(v, pending, result, policy=policy)
    left, right = result.panels
    if case_id == 804:
        assert current == (45, 5) and alt == (59, 54)
        assert left.prefers_return and right.prefers_return
        assert result.move == alt
    elif case_id == 979:
        assert left.new_threats and right.new_threats
        assert result.move == current
    else:
        assert left.gain > 0 and right.gain > 0
        assert right.weaker_attack
        assert result.move == current
    assert player.step(own, 0, first, events, pending) == (result.move, None)
    with pytest.raises(ValueError, match="stale"):
        policy(v, replace(pending, cover=replace(pending.cover, move=alt)))
    with pytest.raises(ValueError, match="invalid deferred"):
        policy(v, replace(pending, deferred=(0, 0)))


def test_destination_has_changed_despite_identical_coordinates():
    _, _, v, current, alt = case(2070)
    assert alt in v.actions and alt != current
    j = alt[1]
    assert Evidence(v.history[:-2]).at.get(j) != Evidence(v.history).at.get(j)
    assert tempo.reconsider(None, v, current, alt) == tempo.Decision(current)


def test_no_illegal_or_unmasked_proposals():
    _, _, v, current, alt = case(804)
    assert tempo.candidates(v, current, alt)
    assert not tempo.candidates(v, current, current)
    assert not tempo.candidates(v, current, (0, 0))
    with pytest.raises(ValueError, match="illegal"):
        tempo.candidates(v, (0, 0), alt)
    board = list(v.board)
    board[board.index(-13)] = -2
    with pytest.raises(ValueError, match="unmasked"):
        tempo.candidates(replace(v, board=tuple(board)), current, alt)


@pytest.mark.parametrize("depth", [1, 2, 3])
def test_preserve_unconditional_safety(monkeypatch, depth):
    _, _, v, current, alt = case(804)

    def losing(self, moves, d, hold):
        return set(moves) if hold and (d != depth or moves == [current]) else set()

    monkeypatch.setattr(tempo.Defence, "check", losing)
    assert not tempo.candidates(v, current, alt)


@pytest.mark.parametrize(
    "gain,threats,weaker",
    [(0.0, 0, False), (-0.01, 0, False), (0.4, 1, False), (0.4, 0, True)],
)
def test_single_panel_veto(player, monkeypatch, gain, threats, weaker):
    _, _, v, current, alt = case(804)
    panels = (tempo.Panel(gain, threats, weaker), tempo.Panel(1.0, 0, False))

    def compare(actor, view, ev, rows, pair, seed):
        return panels[tempo.SEEDS.index(seed)]

    monkeypatch.setattr(tempo, "compare", compare)
    assert tempo.reconsider(player.actor, v, current, alt) == tempo.Decision(
        current, panels=panels
    )


def test_stress_recomputes_choices_and_excludes_decision_draws(player, monkeypatch):
    own, events, v, m, a = case(804)
    assert deferred_stress.fork(player.actor, own, events) == (v, (m, a))
    used = set()
    draw = tempo.draw

    def track(view, evidence, rows, seed):
        for b in draw(view, evidence, rows, seed):
            if seed in tempo.SEEDS:
                used.add(tuple(b))
            yield b

    monkeypatch.setattr(tempo, "draw", track)
    boards = deferred_stress.formations(player.actor, v)
    assert used and len(set(map(tuple, boards))) == 4
    assert used.isdisjoint(map(tuple, boards))
    assert boards == deferred_stress.formations(player.actor, v)
    own, events, *_ = case(979)
    with pytest.raises(ValueError, match="no change"):
        deferred_stress.fork(player.actor, own, events)
