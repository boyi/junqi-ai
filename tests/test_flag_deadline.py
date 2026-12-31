"""Only the friendly deployment and public events of 132/113 are fixtures."""

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from junqi.challenge119 import reverse
from junqi.envs.game import reconstruct, rotate
from junqi.search import flag_deadline as deadline
from junqi.search.tree import Simulation
from scripts import partition_check as ck

DATA = json.loads(Path(__file__).with_name("flag_deadline.json").read_text())
OWN = [0] * 30 + DATA["own"]
H = DATA["events"]
V = reconstruct(OWN, 0, 0, H)
ATTACK = (48, 53)


@pytest.fixture
def actor(monkeypatch):
    prior = torch.ones((25, 12))
    prior[:, 3:7] = 3.0
    contact = prior.clone()
    monkeypatch.setattr(deadline, "posterior", lambda net, v, e, row: contact)
    return SimpleNamespace(
        search=SimpleNamespace(distribution=lambda e, h: prior),
        prior=prior,
        contact=contact,
    )


def test_replacement_only_on_quiet_ply_70_with_no_safe_contact(actor):
    assert V.quiet == 69
    result = deadline.escape(actor, V, ATTACK)
    assert result.backed() and result.move == (5, 0)
    assert result.danger.ranks == (4, 5, 6, 7)
    assert result.danger.weight == result.contact == 0.75
    assert deadline.escape(actor, replace(V, quiet=68), ATTACK) is None
    assert deadline.escape(actor, V, result.move) is None
    assert deadline.escape(actor, replace(V, actions=(ATTACK,)), ATTACK) is None
    with pytest.raises(ValueError, match="unmasked"):
        deadline.escape(actor, replace(V, board=(-2, *V.board[1:])), ATTACK)
    with pytest.raises(ValueError, match="illegal"):
        deadline.escape(actor, V, (0, 0))


def test_cutoffs_and_disagreement(actor):
    actor.contact.fill_(1)
    r = deadline.escape(actor, V, ATTACK)
    assert r.contact == 0.5 and not r.backed()
    d = replace(r.danger, ranks=(4, 5, 6))
    assert not replace(r, contact=0.8, danger=d).backed()
    actor.contact.zero_()
    with pytest.raises(ValueError, match="invalid contact"):
        deadline.escape(actor, V, ATTACK)
    actor.prior.fill_(1)
    assert deadline.escape(actor, V, ATTACK) is None


def test_original_state_survives_a_veto_or_non_deadline(actor):
    actor.contact.fill_(1)
    base = SimpleNamespace(
        actor=actor, step=lambda o, s, f, h, p: (rotate(ATTACK, s), p)
    )
    token = object()
    player = deadline.Player(base)
    assert player.step(OWN, 0, 0, H[:-2], token) == (ATTACK, token)
    assert not player.offer
    assert player.step(OWN, 0, 0, H, token) == (ATTACK, token)
    assert player.offer and not player.change
    actor.contact[:, 3:7] = 3.0
    assert player.step(OWN, 0, 0, H, token) == (ATTACK, token)
    actor.contact.fill_(1)
    assert deadline.Player(base, single=True).step(OWN, 0, 0, H, token) == (
        (5, 0),
        None,
    )


@pytest.mark.parametrize("rank", [1, 2, 3, 4, 5, 6, 7, 10])
def test_all_supported_ranks_identical_views_both_seats_and_terminal_reward(
    actor, rank
):
    opt = deadline.escape(actor, V, ATTACK)
    board = ck.draw(V, opt.danger, rank, 13300 + rank)
    base = SimpleNamespace(
        actor=actor, step=lambda o, s, f, h, p: (rotate(ATTACK, s), p)
    )
    for side in (0, 1):
        b = [-x for x in board[::-1]] if side else board
        own = OWN[::-1] if side else OWN
        h = list(map(reverse, H)) if side else H
        player = deadline.Player(base)
        assert reconstruct(own, side, side, h) == V
        action, post = player.step(own, side, side, h, None)
        assert rotate(action, side) == opt.move and post is None
        assert player.change == (len(H), ATTACK, opt)
        game = ck.Game(b, side)
        for e in h:
            assert tuple(game.step(tuple(e[1:3]))) == tuple(e)
        assert game.step(action)[3] == 0 and game.is_terminal()
        assert game.get_rewards()[side] >= 0
        with pytest.raises(ValueError, match="continued"):
            player.step(own, side, side, h, None)
    sim = Simulation(board, V.history)
    sim.move(ATTACK)
    assert (sim.prefix[-1][3] == 2) == (rank in opt.danger.ranks)
    if rank in opt.danger.ranks:
        sim.move(rotate((53, 58), 1))
        assert sim.game.get_rewards()[0] == -1


def test_original_capture_rejected_by_independent_defence_checker():
    with pytest.raises(ValueError):
        ck.guard(V, ATTACK)
    (q,) = [q for e, q in ck.advance(ck.position(V), ATTACK) if e[-1] == 2]
    a, rs = next((a, rs) for a, rs in ck.replies(q) if a == (53, 58))
    with pytest.raises(ValueError, match="take our flag"):
        list(ck.advance(q, a, rs))
    assert ck.guard(V, (5, 0)) == {}
