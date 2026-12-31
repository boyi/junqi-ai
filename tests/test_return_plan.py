"""Return forecasts use private setups and canonical public prefixes."""

from dataclasses import asdict, replace

import pytest
import torch

from junqi.challenge119 import reverse
from junqi.envs.game import reconstruct, rotate
from junqi.search.tree import Simulation
from scripts import regroup_search as search
from scripts import return_eval as arena
from scripts import return_plan as plan
from scripts.assault_games import BASE, BELIEF

LOCAL = pytest.mark.skipif(
    not (BASE.exists() and BELIEF.exists()), reason="local assets"
)

# 127 game 115, our private setup and public information only.
# fmt: off
OWN = [0]*30 + [
    2, 1, 2, 6, 3, 7, 0, 10, 0, 10, 8, 1, 0, 1, 7,
    2, 0, 5, 0, 3, 4, 11, 11, 3, 5, 9, 12, 11, 6, 4,
]
H = [
    [0, 37, 38, 0, -1, -1], [1, 27, 21, 0, -1, -1],
    [0, 34, 29, 3, -1, -1], [1, 24, 34, 0, -1, -1],
    [0, 39, 34, 3, -1, -1], [1, 21, 27, 0, -1, -1],
    [0, 44, 24, 0, -1, -1], [1, 27, 23, 0, -1, -1],
    [0, 38, 34, 0, -1, -1], [1, 19, 24, 2, -1, -1],
    [0, 24, 14, 1, -1, -1], [1, 18, 13, 0, -1, -1],
    [0, 34, 19, 0, -1, -1], [1, 13, 14, 1, -1, -1],
    [0, 35, 36, 0, -1, -1], [1, 14, 13, 0, -1, -1],
    [0, 19, 18, 0, -1, -1], [1, 23, 29, 0, -1, -1],
]
NEXT = [[0,36,35,0,-1,-1],[1,29,44,0,-1,-1],[0,18,19,0,-1,-1]]
# fmt: on
OLD = (36, 35)
ALT = (18, 19)


def test_first_and_second_return_are_detected_before_moving():
    v = reconstruct(OWN, 0, 0, H)
    assert plan.independent(v, OLD) and not plan.closing(v)
    assert not plan.independent(v, ALT)
    assert plan.yields(v, OLD)
    assert not plan.independent(replace(v, quiet=3), OLD)
    w = reconstruct(OWN, 0, 0, H + NEXT[:2])
    assert plan.independent(w, ALT) and plan.closing(w)
    assert arena.screen(OWN, 0, H + NEXT) == {False: [19], True: [21]}
    assert arena.cycles(H + NEXT) == 1
    assert not arena.cycles(H + NEXT[:2])
    assert not arena.cycles(H + NEXT[:2] + [[0, 18, 23, 0, -1, -1]])


def test_transpose_preserves_legal_view_without_overwriting_history():
    for side in (0, 1):
        own = OWN[::-1] if side else OWN
        h = list(map(reverse, H)) if side else H.copy()
        before = list(h)
        v = reconstruct(own, side, side, h)
        alt = plan.transpose(v, own, side, side, h)
        assert h == before
        assert alt[-4] == h[-2] and alt[-2] == h[-4]
        u = reconstruct(own, side, side, alt)
        assert u.history != v.history and replace(u, history=v.history) == v


def test_tracks_engineer_detours_and_obstructed_straights():
    b = [0] * 60
    b[30] = 2
    b[26] = -13
    assert plan.routes(b, (30, 35), (26, 31)) == (True, False)
    # A second possible route via 27 and 32 must also be blocked.
    b[27] = 3
    for i in (28, 29, 32):
        b[i] = 2
    assert plan.routes(b, (28, 33), (26, 31)) == (False, False)
    c = [0] * 60
    c[25] = -13
    c[31] = 2
    assert plan.routes(c, (31, 26), (25, 29)) == (True, False)
    assert plan.routes(c, (31, 32), (25, 29)) == (True, True)


def test_thresholds_priority_and_one_pair_only():
    o = plan.Offer(19, OLD, ALT, False, False, (4, 3, 0))
    assert o.accept("forecast") and o.accept("intent")
    assert o.accept("early") and not o.accept("late")
    for counts in (None, (3, 0, 0), (5, 5, 0), (4, 5, 0), (5, 0, 1)):
        assert not replace(o, counts=counts).accept("intent")
    assert not replace(o, clears=True).accept("forecast")
    assert replace(o, clears=True).accept("intent")
    d = {
        "early": {"offer": asdict(o), "score": 0},
        "late": {"offer": asdict(replace(o, late=True))},
    }
    assert arena.select(d, "late") == "late"
    assert arena.select(d, "forecast") == "early"
    d["early"].update(score=1, events=[], board=[])
    assert arena.select(d, "forecast") == "early"
    assert arena.select({}, "intent") == "base"
    assert plan.blocked(object(), 18)
    assert plan.blocked(search.State(search.reserve.Pending(), False), 18)
    assert plan.blocked(search.State(search.reserve.Pending(until=19), True), 18)
    assert not plan.blocked(search.State(search.reserve.Pending(), True), 18)


def test_infeasible_samples_decline_and_malformed_record_fails(monkeypatch):
    def fail(*a, **kw):
        raise ValueError("no compatible sample")

    monkeypatch.setattr(plan, "armies", fail)
    v = reconstruct(OWN, 0, 0, H)
    assert plan.predict(None, None, v, OLD, ALT, OWN, 0, 0, H, None) is None
    with pytest.raises(ValueError, match="control"):
        arena.verify({"score": 1, "events": H}, [], H, 0, None)
    with pytest.raises(ValueError, match="unmasked"):
        plan.check(replace(v, board=(-6, *v.board[1:])))


@LOCAL
@torch.no_grad()
def test_forecast_from_prefix_only_preserves_both_seats(monkeypatch):
    search.setup()
    base, head = arena.controller("128")
    state = search.State(search.reserve.Pending(), used=True)
    control = reconstruct(OWN, 0, 0, H)
    armies = plan.armies(base.base, control)
    assert len(armies) == plan.DRAWS and len(set(map(tuple, armies))) == plan.DRAWS
    for b in armies:
        assert Simulation(b, control.history).decision() == control
    for side in (0, 1):
        own = OWN[::-1] if side else OWN
        h = list(map(reverse, H)) if side else H
        assert reconstruct(own, side, side, h) == control
        tr = plan.Trial(base, "intent", head)
        m, post = tr.step(own, side, side, h, state)
        assert tr.offer == plan.Offer(19, OLD, ALT, False, True, (5, 0, 0))
        assert post == state and rotate(m, side) == ALT
        assert not tr.offer.accept("forecast")
    monkeypatch.setattr(plan, "safe_replacement", lambda *args: None)
    tr = plan.Trial(base, "intent", head)
    assert tr.step(OWN, 0, 0, H, state) == (OLD, state) and tr.offer is None


def test_no_reranking_after_an_offer():
    class Fixed:
        actor = None

        def step(self, *a):
            return OLD, None

    t = plan.Trial(Fixed())
    first = plan.Offer(19, OLD, ALT, False, False, (1, 0, 0))
    t.offer = first
    assert t.step(OWN, 0, 0, H) == (OLD, None)
    assert t.offer == first


def test_audit_rejects_missing_duplicate_wrong_phase_and_bad_votes(monkeypatch):
    from scripts import return_audit as audit

    row = {"board": OWN, "first": 0, "score": 0, "events": H + NEXT}
    o = plan.Offer(19, OLD, ALT, False, True, (5, 0, 0))
    line = {"offer": asdict(o), "events": H + [[0, *ALT, 0, -1, -1]], "score": 1}
    record = {"game": 1, "branches": {"early": line}}
    monkeypatch.setattr(arena, "result", lambda *_: 1)

    def checked(*records):
        return audit.validate([row], "119", records)

    assert checked(record)[1]["early"] == line
    with pytest.raises(ValueError, match="incomplete"):
        checked()
    with pytest.raises(ValueError, match="repeated"):
        checked(record, record)
    with pytest.raises(ValueError, match="offer"):
        checked({"game": 1, "branches": {"late": line}})
    line["offer"]["counts"] = [9, 0, 0]
    with pytest.raises(ValueError, match="forecast"):
        checked(record)
    line["offer"] = asdict(o)
    line["score"] = 0
    with pytest.raises(ValueError, match="branch"):
        checked(record)
    assert audit.closes(row["events"], 19)
    assert not audit.closes(line["events"], 19)
    back = H + [NEXT[2], NEXT[1], NEXT[0]]
    assert audit.reverse_order(back) == 1 and arena.cycles(back) == 0
    assert not audit.reverse_order(H + NEXT)


def test_replay_page_keeps_only_own_setup_and_public_moves():
    from scripts import return_study as study

    r = {
        "board": [-8] * 30 + OWN[30:],
        "n": 0,
        "first": 0,
        "score": 0,
        "events": H + NEXT,
    }
    o = plan.Offer(19, OLD, ALT, False, True, (5, 0, 0))
    line = {"offer": asdict(o), "events": H + [[0, *ALT, 0, -1, -1]], "score": 1}
    items = list(study.entries([r], {1: {"early": line}}, "127"))
    pack = items[0][2]
    assert pack["own"] == OWN[30:] and "board" not in pack
    assert pack["intent"] == 1 and pack["forecast"] == 0
    assert pack["at"] == 18 and len(pack["games"]) == 2
    html = study.page(items)
    assert "此前四手" in html and 'id="p0"' in html and "-8,-8,-8" not in html
    assert "均为所有" not in html


# 123 extra game 8. The invader has taken our general and moved to H5.
# fmt: off
HOME = [0]*30 + [
    1, 9, 3, 3, 8, 10, 0, 3, 0, 4, 2, 6, 0, 5, 7,
    10, 0, 6, 0, 1, 11, 4, 2, 11, 5, 7, 2, 11, 12, 1,
]
ATTACK = [
    [1,16,21,0,-1,-1],[0,35,36,0,-1,-1],[1,19,23,0,-1,-1],[0,44,38,0,-1,-1],
    [1,14,19,0,-1,-1],[0,32,27,2,-1,-1],[1,9,13,0,-1,-1],[0,38,32,0,-1,-1],
    [1,12,17,0,-1,-1],[0,34,29,1,-1,-1],[1,5,11,0,-1,-1],[0,29,28,1,-1,-1],
    [1,27,28,2,-1,-1],[0,28,26,1,-1,-1],[1,21,26,1,-1,-1],[0,43,38,0,-1,-1],
    [1,26,29,0,-1,-1],[0,40,35,0,-1,-1],[1,29,39,1,-1,-1],
]
# fmt: on


def test_fourth_reply_loss_and_bomb_defence_without_a_hidden_board(monkeypatch):
    from scripts import return_cover as cover

    v = reconstruct(HOME, 0, 1, ATTACK)
    d = plan.Defence(v)
    old, bomb = (32, 27), (36, 42)
    assert d.guard.known[39] == {9}
    assert d.check([old], 3, True)
    assert cover.siege.prove(v, d, old, 4, False)
    monkeypatch.setattr(
        cover, "neural_prior", lambda _, u: [a == bomb for a in u.actions]
    )
    saved = cover.protection(None, v, old)
    assert saved.move == bomb and saved.remaining == 3
    # A direct attack down file 5 leaves a public, playable defence.
    h = ATTACK + [[0, *bomb, 0, -1, -1], [1, 39, 49, 1, -1, -1]]
    w = reconstruct(HOME, 0, 1, h)
    mask = cover.approach.project(saved, w)
    follow = (42, 48)
    assert len(w.actions) == 29
    assert {m for m in w.actions if cover.approach.held(w, mask, m, 3)} == {follow}
    assert plan.Defence(w).check(w.actions, 3, False) == set(w.actions) - {follow}
    wrong = next(m for m in w.actions if m != follow)
    assert cover.approach.resume(None, w, wrong, saved).move == follow
    # With the SAME incoming move after the original choice, every reply loses.
    u = reconstruct(HOME, 0, 1, ATTACK + [[0, *old, 0, -1, -1], h[-1]])
    assert len(u.actions) == 36
    assert plan.Defence(u).check(u.actions, 3, False) == set(u.actions)
    monkeypatch.setattr(cover.approach, "held", lambda *_: False)
    assert cover.protection(None, v, old) is None


def test_bomb_protection_preserves_prior_plans(monkeypatch):
    from scripts import return_cover as cover

    class Player:
        actor = None

        def step(self, *args):
            return (32, 27), args[-1]

    trial = cover.Trial(Player())
    state = object()
    monkeypatch.setattr(cover, "protection", lambda *_: pytest.fail("active plan"))
    assert trial.step(HOME, 0, 1, ATTACK, state) == ((32, 27), state)


def test_different_hidden_ranks_refute_different_alternatives():
    from scripts.return_audit import rank_risk

    # 129 game 123. Only public events and the lower half of the board.
    # fmt: off
    own = [0]*30 + [
        2, 1, 9, 6, 4, 10, 0, 3, 0, 10, 5, 2, 0, 8, 2,
        7, 0, 1, 0, 6, 1, 11, 11, 3, 4, 7, 12, 11, 3, 5,
    ]
    history = [
        [0, 32, 27, 1, -1, -1], [1, 28, 27, 3, 56, 1], [0, 39, 38, 0, -1, -1],
        [1, 24, 23, 0, -1, -1], [0, 38, 32, 0, -1, -1], [1, 29, 32, 3, -1, -1],
        [0, 43, 38, 0, -1, -1], [1, 23, 27, 0, -1, -1], [0, 34, 19, 2, -1, -1],
        [1, 27, 32, 0, -1, -1], [0, 33, 32, 3, -1, -1], [1, 19, 44, 1, -1, -1],
        [0, 38, 44, 1, -1, -1], [1, 14, 39, 0, -1, -1], [0, 44, 39, 1, -1, -1],
        [1, 25, 30, 1, -1, -1], [0, 35, 30, 3, -1, -1], [1, 20, 30, 0, -1, -1],
        [0, 40, 30, 3, -1, -1], [1, 15, 40, 0, -1, -1], [0, 41, 46, 0, -1, -1],
        [1, 26, 25, 0, -1, -1], [0, 45, 40, 1, -1, -1], [1, 25, 40, 1, -1, -1],
        [0, 50, 45, 0, -1, -1], [1, 40, 45, 1, -1, -1], [0, 39, 14, 0, -1, -1],
        [1, 10, 40, 0, -1, -1], [0, 31, 5, 3, -1, -1], [1, 22, 27, 0, -1, -1],
        [0, 14, 13, 0, -1, -1], [1, 9, 44, 0, -1, -1], [0, 49, 44, 1, -1, -1],
        [1, 27, 32, 0, -1, -1], [0, 13, 7, 1, -1, -1], [1, 12, 11, 0, -1, -1],
        [0, 44, 9, 0, -1, -1], [1, 8, 13, 0, -1, -1], [0, 54, 24, 0, -1, -1],
        [1, 45, 50, 0, -1, -1], [0, 7, 6, 2, -1, -1], [1, 13, 9, 1, -1, -1],
        [0, 24, 23, 0, -1, -1], [1, 9, 49, 0, -1, -1], [0, 37, 32, 2, -1, -1],
        [1, 49, 54, 0, -1, -1], [0, 23, 18, 1, -1, -1], [1, 54, 53, 1, -1, -1],
        [0, 18, 13, 0, -1, -1], [1, 53, 52, 2, -1, -1], [0, 13, 7, 0, -1, -1],
        [1, 32, 31, 0, -1, -1], [0, 7, 2, 2, -1, -1], [1, 31, 36, 0, -1, -1],
        [0, 47, 42, 0, -1, -1], [1, 4, 9, 0, -1, -1], [0, 59, 54, 0, -1, -1],
        [1, 9, 54, 3, -1, -1], [0, 42, 38, 0, -1, -1], [1, 36, 42, 0, -1, -1],
        [0, 38, 32, 0, -1, -1], [1, 50, 45, 0, -1, -1],
    ]
    # fmt: on
    v = reconstruct(own, 0, 0, history)
    pool, losses = rank_risk(v, (46, 41), 40)
    assert len(pool) == 30 and pool - losses[1] == {(46, 40)}
    assert (46, 40) in losses[2]
    assert losses[1] | losses[2] == pool
    assert not any(lost == pool for lost in losses.values())
    with pytest.raises(ValueError, match="uncertain"):
        rank_risk(v, (46, 41), 45)


@pytest.mark.parametrize(
    "reply, expected", [((13, 19), (0, 0, 0)), ((29, 44), (1, 1, 0))]
)
def test_closing_attack_is_not_a_quiet_return(monkeypatch, reply, expected):
    from random import Random

    from junqi.search.sampling import Sampler, opening

    v = reconstruct(OWN, 0, 0, H)
    ev = plan.Evidence(v.history, stable_sampling=True)
    b = opening(v)
    for token, rank in Sampler(ev, [[1] * 12] * 25).draw(Random(129)).items():
        b[token] = -rank
    assert Simulation(b, v.history).decision() == v
    monkeypatch.setattr(plan, "armies", lambda *args, **kwargs: [b])
    monkeypatch.setattr(plan, "choose", lambda actor, opp: rotate(reply, 1))

    class Player:
        actor = None

        def step(self, own, side, first, h, post):
            u = reconstruct(own, side, first, h)
            if tuple(h[-2][1:3]) == OLD:
                # After C4 -> D5, our bomb can attack D5. The preceding
                # six plies are quiet but the closing move is a capture.
                assert u.quiet >= 6
                assert bool(u.board[19]) == (reply == (13, 19))
                return ALT, None
            return OLD, None

    p = Player()
    assert plan.predict(p, p, v, OLD, ALT, OWN, 0, 0, H, None) == expected
