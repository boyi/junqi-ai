"""094 #223, before the attack. No opposing deployment in the fixture."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from junqi._engine import rail_breach, rail_hold

from junqi.envs.game import reconstruct, rotate
from junqi.search.counter import (
    CounterPlayer,
    State,
    intercept,
    response,
    start,
    window,
)
from junqi.search.rescue import Defence
from junqi.search.tree import Simulation
from scripts.window_audit import worlds

BASE = Path(__file__).parents[1] / "experiments" / "061.pt"
OLD = (35, 36)
PROBE = (32, 27)
BLOCK = (33, 34)
TRADE = (31, 34)


def case():
    r = json.loads(Path(__file__).with_name("rail_case.json").read_text())
    return r["own"], r["events"]


def flip(i):
    return i // 5 * 5 + 4 - i % 5 if i >= 0 else i


def mirror(m):
    return tuple(flip(i) for i in m)


@pytest.mark.parametrize("side", [0, 1])
def test_horizontal_and_vertical(side):
    own, events = case()
    if side:
        own = [own[flip(i)] for i in range(60)]
        events = [
            [p, flip(i), flip(j), k, flip(x), flip(y)] for p, i, j, k, x, y in events
        ]
    v = reconstruct(own, 0, 0, events)
    q = start(v, mirror(OLD) if side else OLD)
    assert q.rank == 8
    actions = [q.move, *(r.move for r in q.state.replies)]
    assert actions == [mirror(a) if side else a for a in (PROBE, BLOCK, TRADE)]


def test_conditional_not_certain():
    own, events = case()
    v = reconstruct(own, 0, 0, events)
    d = Defence(v)
    path = window(v, OLD)
    assert path == (27, 28, 29, 34, 39, 44, 49, 54, 59, 58)

    def test(rank, budget=1000000, m=OLD):
        return rail_breach(v.board, d.masks, v.quiet, m, path, rank, budget)

    assert test(8) and not test(2) and not test(8, 0)
    assert not test(8, m=PROBE)
    with pytest.raises(ValueError):
        test(9)
    with pytest.raises(ValueError):
        test(8, 1000001)
    with pytest.raises(ValueError):
        test(8, m=(1, 99))
    for track in ((), (27, 100, 58), (27, 29)):
        with pytest.raises(ValueError):
            rail_breach(v.board, d.masks, v.quiet, OLD, track, 8, 1000)


def test_mask_and_draw():
    own, events = case()
    v = reconstruct(own, 0, 0, events)
    b = list(v.board)
    b[27] = -8
    with pytest.raises(ValueError, match="unmasked"):
        start(replace(v, board=tuple(b)), OLD)
    assert not start(replace(v, quiet=69), OLD)
    assert not start(v, PROBE)
    assert not intercept(v.board, window(v, OLD), 8, OLD, 1)


def test_cancel_or_follow():
    own, events = case()
    v = reconstruct(own, 0, 0, events)
    state = start(v, OLD).state
    loss = [0, 32, 27, 2, -1, -1]
    attack = [1, 27, 29, 0, -1, -1]
    u = reconstruct(own, 0, 0, [*events, loss, attack])
    assert response(u, state).move == BLOCK
    assert response(u, State()) is None
    assert (
        response(reconstruct(own, 0, 0, [*events, loss, [1, 27, 32, 0, -1, -1]]), state)
        is None
    )
    u = reconstruct(
        own,
        0,
        0,
        [*events, loss, attack, [0, 33, 34, 0, -1, -1], [1, 29, 28, 0, -1, -1]],
    )
    assert response(u, State(replies=state.replies[1:])) is None


def test_distinct_hidden_worlds():
    own, events = case()
    v = reconstruct(own, 0, 0, events)
    seen = set()
    for _, b in worlds(v, 950048):
        u = Simulation(b, v.history).decision()
        assert u == v and start(u, OLD).move == PROBE
        seen.add(tuple(b))
    assert len(seen) == 2


@pytest.mark.skipif(not BASE.exists(), reason="requires 061")
def test_player_both_seats():
    torch.set_num_threads(1)
    player = CounterPlayer(BASE)
    own, events = case()
    events.extend(
        [
            [0, 32, 27, 2, -1, -1],
            [1, 27, 29, 0, -1, -1],
            [0, 33, 34, 0, -1, -1],
            [1, 29, 34, 1, -1, -1],
        ]
    )
    for side in (0, 1):
        b = own[::-1] if side else own
        past = (
            [
                [
                    1 - p,
                    *rotate((i, j), 1),
                    k,
                    59 - y if y >= 0 else -1,
                    59 - x if x >= 0 else -1,
                ]
                for p, i, j, k, x, y in events
            ]
            if side
            else events
        )
        state = State()
        for t, m in zip((48, 50, 52), (PROBE, BLOCK, TRADE), strict=True):
            a, state = player.step(b, side, side, past[:t], state)
            assert a == rotate(m, side)
        assert state == State()


def test_shorter_advance_replans():
    own, events = case()
    state = start(reconstruct(own, 0, 0, events), OLD).state
    events += [[0, 32, 27, 2, -1, -1], [1, 27, 28, 0, -1, -1]]
    q = response(reconstruct(own, 0, 0, events), state)
    assert q.kind == "adjust" and q.move == BLOCK
    events += [[0, *q.move, 0, -1, -1], [1, 28, 29, 0, -1, -1]]
    q = response(reconstruct(own, 0, 0, events), q.state)
    assert q is not None and q.move != TRADE
    events += [[0, *q.move, 0, -1, -1], [1, 29, 34, 1, -1, -1]]
    q = response(reconstruct(own, 0, 0, events), q.state)
    assert q.move == TRADE and q.state == State()


def test_no_speculative_quiet_shift():
    # 094 #15. C5 can still be a junior officer. In the original replay
    # vacating K3 turned a win into a loss.
    r = json.loads(Path(__file__).with_name("rail_decoy.json").read_text())
    v = reconstruct(r["own"], 0, 1, r["events"])
    assert min(Defence(v).guard.known[14]) == 3
    assert start(v, (36, 32), broad=True).move == (52, 54)
    assert start(v, (36, 32)) is None


def test_turning_rail_move_cannot_take_battalion_commander():
    # 093 #64, synthetic heavy-attacker branch. After the equal exchange,
    # only an engineer can get from C5 to K2. It loses to the battalion.
    r = json.loads(Path(__file__).with_name("rail_turn.json").read_text())
    v = reconstruct(r["own"], 0, 0, r["events"])
    m = (34, 30)
    d = Defence(v)
    assert (
        v.board[51] == 4 and v.board[34] == 7 and d.guard.known[30] == set(range(3, 8))
    )
    assert not d.check([m], 2, True)
    assert rail_hold(v.board, d.masks, v.quiet, m)
    r0 = reconstruct(r["own"], 0, 0, r["events"][:-4])
    first = start(r0, (20, 10), broad=True)
    assert first.move == (34, 30)
    second = response(reconstruct(r["own"], 0, 0, r["events"][:-2]), first.state)
    assert second.move == (39, 34)
    assert response(v, second.state).move == m


def test_guarding_the_gate_has_a_three_turn_certificate():
    # Post-experiment diagnostic, 095 #183. A missing proof for the
    # original move does not imply a forced loss or justify using a rank.
    r = json.loads(Path(__file__).with_name("rail_camp.json").read_text())
    v = reconstruct(r["own"], 0, r["events"][0][0], r["events"])
    d = Defence(v)
    race = (54, 9)
    stay = (54, 53)
    assert v.board[54] == 8 and v.board[58] == 12 and v.board[46] == -13
    assert d.guard.known[46] == {2, 3, 4, 5, 6, 7, 10}
    assert d.check([race, stay], 3, True) == {stay}
    assert not d.check([race], 3, False)
    for _, b in worlds(v, 95183):
        u = Simulation(b, v.history).decision()
        assert u == v and Defence(u).check([race, stay], 3, True) == {stay}
