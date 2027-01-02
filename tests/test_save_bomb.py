"""Masked machine positions only. Opposing ranks are resampled by the referee."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from junqi._engine import Game

from junqi import challenge119, challenge184
from junqi.envs.game import reconstruct, rotate
from junqi.search import advance140, clean_capture, save_bomb
from junqi.search.evidence import Evidence, combat
from junqi.search.guard import Guard
from scripts import route_variants, save_worlds
from scripts.branch_audit import unchanged

CASES = json.loads(Path(__file__).with_name("save_bomb_cases.json").read_text())
ROOT = Path(__file__).parents[1]


def view(case):
    assert all(r >= 0 for r in case["own"]) and not any(case["own"][:30])
    return reconstruct(case["own"], 0, case["first"], case["history"])


@pytest.mark.parametrize("case", CASES, ids=lambda c: f"{c['group']}-{c['game']}")
def test_screen_against_real_countercaptures(case):
    v = view(case)
    old = tuple(case["old"])
    g = Guard(v, Evidence(v.history))
    new = save_bomb.propose(v, old)
    if case["new"] is None:
        # A certain marshal must not be allowed to escape for a free capture.
        assert clean_capture.available(g) and g.known[old[1]] == {9}
        assert new is None
        return
    assert new == tuple(case["new"])
    assert all(combat(v.board[new[0]], r) == 1 for r in g.known[new[1]])
    for b in route_variants.draws(v, 12, 18501):
        f, line = case["first"], case["history"]
        for own, s, first, events in unchanged(v, b, f, line):

            def step(*args, s=s):
                return rotate(old, s), advance140.State()

            player = save_bomb.Player(SimpleNamespace(actor=None, step=step))
            assert player.step(own, s, first, events) == (
                rotate(new, s),
                advance140.State(),
            )

        game = Game(b, f)
        for e in line:
            assert game.step(tuple(e[1:3])) == e
        assert game.step(new)[3] == 1
        if not game.is_terminal():
            board = game.get_global_state()[0]
            assert all(
                combat(-board[i], board[j]) == 2
                for i, j in game.get_legal_actions()
                if j == new[1]
            )


def test_must_defer_to_defensive_veto(monkeypatch):
    case = CASES[1]
    v = view(case)
    old, new = tuple(case["old"]), tuple(case["new"])
    assert save_bomb.kind(v, old, new) == "reply"
    assert save_bomb.propose(v, old) == new
    monkeypatch.setattr(save_bomb.pursuit, "screen", lambda *_: set())
    assert save_bomb.propose(v, old) is None


@pytest.mark.parametrize("incoming", [True, False])
def test_never_interrupt_plans(incoming):
    case = CASES[0]
    old = tuple(case["old"])
    plan = advance140.State(warned=True)
    pending, post = (plan, advance140.State()) if incoming else (None, plan)
    base = SimpleNamespace(actor=None, step=lambda *args: (old, post))
    player = save_bomb.Player(base)
    assert player.step(case["own"], 0, case["first"], case["history"], pending) == (
        old,
        post,
    )


def test_public_prefix_has_no_state_and_rotates_for_either_player():
    h = CASES[1]["history"]
    for seat in (0, 1):
        for t, e in enumerate(h):
            role = e[0]
            p = save_worlds.Prefix(None, h, role)
            assert p.step(None, role ^ seat, None, h[:t], None) == (
                rotate(e[1:3], seat),
                None,
            )
            with pytest.raises(ValueError, match="wrong side"):
                save_worlds.Prefix(None, h, role ^ 1).step(
                    None, role ^ seat, None, h[:t], None
                )


@pytest.mark.skipif(
    not all((ROOT / f).exists() for f in challenge119.FILES),
    reason="needs frozen weights",
)
def test_discovery_positions_reproduce_from_either_seat():
    torch.set_num_threads(1)
    bot = challenge184.load()[1].player
    player = save_bomb.Player(bot)
    for case in CASES[:2]:
        v = view(case)
        b = next(route_variants.draws(v, 1, 18502))
        for args in unchanged(v, b, case["first"], case["history"]):
            assert bot.step(*args) == (rotate(case["old"], args[1]), advance140.State())
            assert player.step(*args) == (
                rotate(case["new"], args[1]),
                advance140.State(),
            )


@pytest.mark.parametrize("case", CASES, ids=lambda c: f"{c['group']}-{c['game']}")
def test_tight_rule_only_counters_a_capture_at_a_higher_rank_floor(case):
    v = view(case)
    old = tuple(case["old"])
    expected = tuple(case["new"]) if case["group"] in ("170", "184b") else None
    assert save_bomb.propose(v, old, reply_only=True) == expected
    empty = advance140.State()
    fake = SimpleNamespace(actor=None, step=lambda *_: (old, empty))
    guarded = save_bomb.Player(fake, reply_only=True)
    assert guarded.step(case["own"], 0, case["first"], case["history"]) == (
        expected or old,
        empty,
    )


@pytest.mark.parametrize("ranks", [{1, 8}, {3, 4}, {4, 5}, {1, 9}, {1, 11}, {1, 12}])
def test_conservative_gate_rejects_senior_threat_or_no_floor_gain(monkeypatch, ranks):
    case = CASES[1]
    v = view(case)
    old, new = tuple(case["old"]), tuple(case["new"])
    g = Guard(v, Evidence(v.history))
    # Hold the guaranteed capture and defensive checks fixed to isolate the veto.
    g.known[old[1]] = ranks
    monkeypatch.setattr(save_bomb, "Guard", lambda *_: g)
    monkeypatch.setattr(clean_capture, "available", lambda _: {new})
    monkeypatch.setattr(save_bomb.pursuit, "screen", lambda *_: {new})
    assert save_bomb.propose(v, old, reply_only=True) is None
    assert save_bomb.propose(v, old) == (None if ranks & {9, 11, 12} else new)
