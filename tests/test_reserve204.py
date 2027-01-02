"""Two-seat bomb restraint and four-turn flag defence regressions."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from junqi._engine import Game, coverage_status

from junqi import challenge191
from junqi.envs.game import private_setup, reconstruct, rotate
from junqi.models.flag_signal import draws
from junqi.search import bomb_cover204 as cover
from junqi.search.advance140 import State
from junqi.search.reserve204 import Reserve
from scripts import armies203, certificate204, fresh202, verify204
from scripts.branch_audit import unchanged
from scripts.fresh198 import games, player
from scripts.partition_check import position
from scripts.route_check import advance, replies

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = list(certificate204.examples())


@pytest.fixture(scope="module")
def base():
    if not all((ROOT / name).is_file() for name in challenge191.FILES):
        pytest.skip("requires frozen models")
    torch.set_num_threads(1)
    return player()


def trade():
    _, b, f = list(fresh202.openings())[1]
    events = json.loads((ROOT / "tests/reply203.json").read_text())
    return games.orient(b, f, events, 1)


def view(args):
    b, f, h = args
    return reconstruct(private_setup(b, 0), 0, f, h)


def test_declining_a_bomb_consumes_the_only_offer():
    b, f, h = trade()
    v = view((b, f, h[:46]))
    old, offered = (19, 14), (46, 41)
    later = next(armies203.jobs())[-1]
    policy = Reserve(None)
    assert policy.propose(v, old) is None
    assert not policy.changed
    assert policy.trial.rank == 10 and policy.trial.offered == offered
    assert policy.trial.chosen == old
    assert policy.propose(later, armies203.PAIR[0]) is None
    assert Reserve(None).propose(later, armies203.PAIR[0]) == armies203.PAIR[1]


def test_never_override_an_active_plan_or_take_a_second_trial():
    class Base:
        def step(self, own, seat, *args):
            return rotate(armies203.PAIR[0], seat), State(warned=True)

    _, b, f, h, v = next(armies203.jobs())
    for args in unchanged(v, b, f, h):
        p = Reserve(Base())
        seat = args[1]
        old, new = (rotate(m, seat) for m in armies203.PAIR)
        assert p.step(*args, State(base=object()))[0] == old
        assert p.trial is None
        assert p.step(*args) == (new, State(warned=True))
        assert p.changed
        assert p.step(*args)[0] == old


def test_declined_trade_follows_every_control_event(base):
    b, f, h = trade()
    job = ((1, 1, 1), b, f, h, games.ev.arena.result(b, f, h))
    fork = json.loads(json.dumps(verify204.first203.run(job)))
    row = verify204.run((job, fork))
    assert row["trial"]["ply"] == 47 and row["trial"]["rank"] == 10
    assert row["score"] == 0 and fork["score"] == 1
    with pytest.raises(ValueError, match="pairing"):
        verify204.reference(job, dict(fork, key=[1, 1, 0]))


@pytest.mark.parametrize("case,branches", list(zip(EXAMPLES, [62, 55], strict=True)))
def test_all_first_replies_match_an_independent_public_enumerator(case, branches):
    args, old, m, _ = case
    v = view(args)
    d = cover.danger(v, old)
    assert d is not None
    state = position(v)
    [(_, away)] = advance(state, m)
    expected = {
        event: home
        for a, ranks in replies(away)
        for event, home in advance(away, a, ranks)
    }
    assert len(expected) == branches
    got = list(cover.responses(d, m))
    assert len(got) == branches
    for event, board, masks, clock in got:
        child = expected.pop(event)
        assert child.board == board and child.quiet == clock
        assert {i: mask for i, mask in enumerate(masks) if mask} == {
            i: sum(1 << r for r in ranks) for i, ranks in child.known.items()
        }
    assert not expected
    assert cover.cover(d, old) is None
    assert cover.cover(d, m, budget=1) is None


def test_public_screen_rejects_true_ranks_and_illegal_moves():
    args, old, m, _ = EXAMPLES[0]
    v = view(args)
    board = list(v.board)
    board[20] = -8
    with pytest.raises(ValueError, match="unmasked"):
        cover.screening(replace(v, board=tuple(board)), old)
    with pytest.raises(ValueError, match="illegal"):
        cover.screening(v, (0, 0))
    assert not cover.screening(v, m)
    assert not cover.screening(replace(v, quiet=62), old)
    d = cover.danger(v, old)
    assert d.guard.known[20] == {8}
    assert coverage_status(v.board, d.masks, v.quiet, old, 3, 250000) is True


@pytest.mark.parametrize("case", EXAMPLES)
def test_seat_compatible_army_and_first_follow_up(base, case):
    args, old, move, rush = case
    b, f, h = args
    v = view(args)
    policy = cover.Player(base)
    plans = []
    for army in [b, *draws(v, 1, 408)]:
        for own, seat, first, raw in unchanged(v, army, f, h):
            actual, plan = policy.step(own, seat, first, raw)
            assert rotate(actual, seat) == move
            assert isinstance(plan, cover.Plan)
            plans.append(plan)
    assert plans.count(plans[0]) == 4
    plan = plans[0]
    game = Game(b, f)
    for e in h:
        assert game.step(tuple(e[1:3])) == e
    line = h + [game.step(move), game.step(rush[0])]
    u = view((b, f, line))
    assert plan.response(u) in u.actions
    with pytest.raises(ValueError, match="different defence history"):
        plan.response(v)
    with pytest.raises(ValueError, match="uncovered"):
        replace(plan, answers={}).response(u)
    chosen, post = policy.step(private_setup(b, 0), 0, f, line, plan)
    assert isinstance(post, cover.Cover) and post.depth == 2
    assert chosen in cover.intercept.holds(cover.Defence(u), [chosen], 3)
    assert old != move


@pytest.mark.parametrize("case", EXAMPLES)
def test_mirrors_cover_the_same_flank(case):
    from junqi.search.opening_vote import mirror
    from junqi.search.reflection import action

    args, old, m, _ = case
    v = view(args)
    u = mirror(v)
    for a in v.actions:
        assert cover.screening(v, a) == cover.screening(u, action(a))
    d = cover.danger(u, action(old))
    assert d is not None
    assert cover.cover(d, action(m))


def test_lateral_bomb_move_screens_in_either_direction():
    from junqi.search.opening_vote import mirror
    from junqi.search.reflection import action

    args, old, _, _ = EXAMPLES[1]
    v = view(args)
    u = mirror(v)
    lateral = (old[0], old[0] - 1)
    assert v.board[lateral[1]] == 0
    assert cover.screening(v, lateral)
    assert cover.screening(u, action(lateral))
