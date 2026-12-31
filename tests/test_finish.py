"""The referee may enumerate hidden ranks. The policy sees only a public prefix."""

import json
from collections import Counter
from itertools import product
from pathlib import Path

import pytest
import torch
from junqi._engine import Game, finish_line, forced_lines

from junqi.envs.game import reconstruct
from junqi.models import finisher
from junqi.search import finish
from junqi.search.evidence import Evidence
from junqi.search.sampling import match, opening, supported
from junqi.search.tree import Simulation
from scripts.finish_examples import extract, label
from scripts.fit_finisher import objective
from scripts.recall_trial import verify

MODEL = Path("configs/finish113.json")


def case(idx):
    data = json.loads(Path(__file__).with_name("finish_views.json").read_text())[idx]
    assert set(data) == {"events", "old", "own"}
    return reconstruct(
        [0] * 30 + data["own"], 0, data["events"][0][0], data["events"]
    ), tuple(data["old"])


def armies(v):
    ev = Evidence(v.history)
    known = supported(ev)
    cells = sorted(k for k, r in known.items() if len(r) > 1)
    for options in product(*(sorted(known[i]) for i in cells)):
        prefs = ev.options.copy()
        for i, x in zip(cells, options, strict=True):
            prefs[ev.at[i]] = (x,)
        try:
            army = match(prefs, sorted(prefs, key=lambda k: len(prefs[k])))
        except ValueError:
            continue
        b = opening(v)
        for i, x in army.items():
            b[i] = -x
        s = Simulation(b, v.history)
        assert s.decision() == v
        yield tuple(s.game.get_global_state()[0])


@pytest.mark.parametrize(
    ("idx", "worlds", "leaves"), [(0, 32, {5: 6186, 7: 14}), (2, 8, {5: 304})]
)
def test_every_enemy_response_in_each_live_army(idx, worlds, leaves):
    v, old = case(idx)
    net = finisher.load(MODEL)
    own = opening(v)
    events = [tuple(e[:4] + e[5:]) for e in v.history]
    plan = finish.start(net, v, old)
    assert plan and plan.move != old
    assert v.quiet + 7 < 70  # Game.position resets the clock, which cannot expire here.
    assert not forced_lines(v.board, plan.masks, v.quiet, 4)[1]
    assert label(v) is None
    verify(v, old, plan, policy=lambda u, m: finish.start(net, u, m))
    plans = {(): plan}
    counts = Counter()

    def visit(b, h):
        side = len(h) % 2
        g = Game.position(b, side)
        assert not g.is_terminal() and len(h) < 7
        if side:
            actions = g.get_legal_actions()
        else:
            if h not in plans:
                u = reconstruct(own, 0, events[0][0], events + list(h))
                plans[h] = finish.resume(u, plans[h[:-2]])
            actions = [plans[h].move]
        for a in actions:
            game = Game.position(b, side)
            step = tuple(game.step(a))
            if game.is_terminal():
                assert game.get_rewards()[0] == 1
                counts[len(h) + 1] += 1
            else:
                visit(game.get_global_state()[0], h + (step,))

    boards = set(armies(v))
    assert len(boards) == worlds
    for b in boards:
        visit(b, ())
    assert counts == leaves


def test_order_can_miss_a_proof_in_either_direction():
    net = finisher.load(MODEL)
    v, m = case(0)
    assert finish.start(net, v, m).move == (11, 7)
    assert finish.start(None, v, m) is None
    assert finish.start(net, v, m, fuel=0) is None
    assert finish.start(net, v, m, depth=3) is None
    v, m = case(1)
    assert finish.start(net, v, m) is None
    assert finish.start(None, v, m).move == (9, 8)


def test_untrusted_order_and_quiet_clock():
    v, m = case(2)
    plan = finish.start(finisher.load(MODEL), v, m)
    assert plan.move == (41, 40)

    def search(clock, order, depth=4):
        return finish_line(v.board, plan.masks, clock, depth, order, 4000)[0]

    # I2-I1, a quiet reply, then I1-B4 removes a mine and resets the
    # clock. From 68 the reply reaches the deadline before that combat.
    assert search(67, [plan.move]) == plan.move
    assert search(68, [plan.move]) is None
    assert search(v.quiet, [m]) is None
    with pytest.raises(ValueError, match="illegal"):
        search(v.quiet, [(12, 3)])
    with pytest.raises(ValueError, match="depth"):
        search(v.quiet, [], 6)
    with pytest.raises(ValueError, match="stale"):
        finish.resume(v, plan)
    bad = list(v.board)
    bad[42] = -7
    with pytest.raises(ValueError, match="masked"):
        finish_line(bad, plan.masks, v.quiet, 4, [], 5000)


def test_only_masked_input_at_player_boundary():
    base = Path("experiments/061.pt")
    if not base.exists():
        pytest.skip("requires frozen 061")
    player = finish.FinishPlayer(base, MODEL)
    for idx, expected in (
        (0, [(11, 7), (7, 2), (2, 3)]),
        (2, [(41, 40), (40, 8), (8, 3)]),
    ):
        v, _ = case(idx)
        events = [tuple(e[:4] + e[5:]) for e in v.history]
        pending = None
        for m, reply in zip(
            expected,
            ([(25, 50), (50, 51), None] if idx == 0 else [(42, 47), (47, 52), None]),
            strict=True,
        ):
            a, pending = player.step(opening(v), 0, events[0][0], events, pending)
            assert m == a
            if reply:
                events += [(0, *a, int(a == (40, 8)), -1, -1), (1, *reply, 0, -1, -1)]


def test_positive_set_and_illegal_logits():
    scores = torch.tensor([[2.0, 0.0, 1.0, 99.0]], requires_grad=True)
    legal = torch.tensor([[True, True, True, False]])
    good = torch.tensor([[True, False, True, False]])
    loss = objective(scores, legal, good)
    expected = -torch.log(scores[0, :3].softmax(0)[[0, 2]].sum())
    torch.testing.assert_close(loss[0], expected)
    loss.sum().backward()
    assert scores.grad[0, -1] == 0
    for y in (torch.zeros_like(good), ~legal):
        with pytest.raises(ValueError, match="positive"):
            objective(scores.detach(), legal, y)


def test_refuse_test_armies_during_extraction():
    v, _ = case(2)
    b = opening(v)
    with pytest.raises(ValueError, match="split"):
        extract(({"initial": b}, "train"))


def test_order_with_two_flag_captures():
    b, r = [0] * 60, [0] * 60
    b[56], b[1], r[1] = 12, -12, 1 << 12
    b[0] = b[2] = 3
    for order in [[(2, 1)], [(2, 1), (0, 1)]]:
        assert finish_line(b, r, 0, 1, order, 1) == ((2, 1), 1)
