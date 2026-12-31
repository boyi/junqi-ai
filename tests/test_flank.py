"""One mobile defender. Only public history and the defender's own layout."""

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from junqi._engine import flank_cover

from junqi.envs.game import reconstruct
from junqi.search import flank, last_guard
from junqi.search.evidence import ORIGINS
from junqi.search.recall import survey
from junqi.search.rescue import Defence
from scripts.recall_trial import verify


def case(offset=0):
    data = json.loads(Path(__file__).with_name("flank_view.json").read_text())
    own = [0] * 30 + data["own"]
    events = data["events"] + data["continuation"][:offset]
    return own, events, reconstruct(own, 0, events[0][0], events)


def actor():
    def distribution(e, h):
        return torch.ones((len(ORIGINS), 12))

    return SimpleNamespace(search=SimpleNamespace(distribution=distribution))


def choose(v, pending=None):
    return flank.decide(actor(), v, (42, 36), pending)


def test_only_way_back_from_camp_is_not_the_network_favourite():
    _, _, v = case()
    d = Defence(v)
    result = choose(v)
    assert result.move == (42, 46)
    assert result.pending.ranks == (2,) and result.pending.remaining == 2
    assert d.check(v.actions, 2, True) == set(v.actions)
    assert not d.check(v.actions, 3, True)
    assert set(v.actions) - d.check(v.actions, 3, False) == {result.move}
    assert flank_cover(v.board, d.masks, v.quiet, result.move, 35, 1 << 2)
    assert not flank_cover(
        v.board, d.masks, v.quiet, result.move, 35, (1 << 2) | (1 << 3)
    )
    verify(v, None, result, policy=choose)


def test_cannot_mix_answers_for_different_hidden_ranks():
    _, _, v = case()
    plan = choose(v).pending
    samples = survey(v, 35, {2, 5})
    assert len(samples) == 6
    outcomes = []
    seen = set()
    for b, sim in samples:
        sim.move(plan.move)
        sim.move((24, 9))  # H1 to K1, in the opponent's coordinates
        u = sim.decision()
        seen.add(u)
        d = Defence(u)
        assert d.check(u.actions, 1, True)
        escape = set(u.actions) - d.check(u.actions, 2, False)
        assert escape == {(46, 50)}
        q = flank.resume(None, u, (46, 42), plan)
        assert q.move in escape and not d.check([q.move], 1, True)
        assert q.pending.remaining == 1
        sim.move(q.move)
        outcomes.append((-b[plan.token], sim.prefix[-1][3]))
    assert len(seen) == 1
    assert set(outcomes) == {(2, 1), (5, 2)}


def test_refuse_exception_when_another_escape_is_unresolved(monkeypatch):
    own, events, v = case()
    plan = choose(v).pending
    u = reconstruct(
        own, 0, 0, events + [[0, 42, 46, 0, -1, -1], [1, 35, 50, 0, -1, -1]]
    )
    original = Defence.check

    def uncertain(self, actions, depth, hold):
        result = original(self, actions, depth, hold)
        if not hold and depth == 2:
            result.discard((46, 42))
        return result

    monkeypatch.setattr(Defence, "check", uncertain)
    with pytest.raises(ArithmeticError, match="missing flank"):
        flank.resume(None, u, (46, 42), plan)


def test_pledge_expires_and_cannot_be_reused():
    _, _, v = case()
    _, _, u = case(2)
    _, _, w = case(4)
    plan = choose(v).pending
    q = flank.resume(None, u, (46, 51), plan)
    assert q.move == (46, 51) and q.pending.remaining == 1
    assert flank.resume(None, w, (51, 53), q.pending) == flank.Decision((51, 53))
    with pytest.raises(ValueError, match="stale"):
        flank.resume(None, w, (51, 53), plan)
    with pytest.raises(ValueError, match="invalid"):
        flank.resume(None, u, (46, 51), replace(plan, remaining=0))


def test_loss_claim_and_shared_proof_required(monkeypatch):
    _, _, v = case()
    m = (42, 36)
    monkeypatch.setattr(flank, "covers", lambda *args: False)
    assert choose(v) == flank.Decision(m)
    with pytest.raises(ValueError, match="illegal"):
        flank.rescue(None, v, (0, 0))
    board = list(v.board)
    board[35] = -2
    with pytest.raises(ValueError, match="unmasked"):
        flank.rescue(None, replace(v, board=tuple(board)), m)
    assert not flank.eligible(replace(v, quiet=65))
    assert not flank.eligible(replace(v, history=()))


@pytest.mark.parametrize("cell,mask", [(35, 0), (35, 2), (60, 4), (56, 4)])
def test_rust_rejects_inconsistent_intruder(cell, mask):
    _, _, v = case()
    with pytest.raises(ValueError, match="invalid intruder"):
        flank_cover(v.board, Defence(v).masks, v.quiet, (42, 46), cell, mask)


def test_last_turn_can_start_fresh_defence_without_breaking_the_first(monkeypatch):
    monkeypatch.setattr(
        flank.intruder, "neural_prior", lambda _, v: [1.0] * len(v.actions)
    )
    _, _, v = case(20)
    _, _, u = case(22)
    _, _, w = case(24)
    d = Defence(v)
    before = d.masks.copy()
    assert last_guard.threatened(v, d, (51, 50), 42)
    assert d.masks == before
    q = last_guard.decide(actor(), v, (51, 50))
    assert q.move == (51, 46) and d.check([q.move], 3, True)
    assert set(q.pending.ranks) == d.guard.known[42]
    r = last_guard.decide(actor(), u, (46, 52), q.pending, renew=True)
    assert r.pending.remaining == 1
    old = (52, 48)
    assert last_guard.decide(actor(), w, old, r.pending) == flank.Decision(old)
    renewed = last_guard.decide(actor(), w, old, r.pending, renew=True)
    assert renewed.move != old and renewed.pending.remaining == 2
    assert Defence(w).check([renewed.move], 1, True)


def test_private_player_follows_actual_public_history():
    path = Path(__file__).resolve().parents[1] / "junqi/web/tactic061.pt"
    if not path.is_file():
        pytest.skip("requires local 061 weights")
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        player = last_guard.LastGuardPlayer(path, renew=True)
        plan = None
        for i, target in [
            (0, (42, 46)),
            (2, (46, 51)),
            (4, (51, 53)),
            (20, (51, 46)),
            (22, (46, 52)),
            (24, (52, 53)),
        ]:
            own, events, _ = case(i)
            action, plan = player.step(own, 0, 0, events, plan)
            assert action == target
    finally:
        torch.set_num_threads(previous)
