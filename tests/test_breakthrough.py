"""Private regressions. Only the separate referee enumerates hidden armies."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
from junqi._engine import finish_line

from junqi.envs.game import reconstruct, rotate
from junqi.models import finisher
from junqi.search import breakthrough as bt
from junqi.search import finish
from junqi.search.evidence import Evidence
from junqi.search.sampling import opening, supported
from scripts.breakthrough_audit import audit, cases
from scripts.breakthrough_examples import extract
from scripts.fit_breakthrough import examples
from scripts.recall_trial import verify
from scripts.window_audit import worlds

WEIGHTS = bt.load("configs/breakthrough114.json")
VIEWS = list(cases(Path(__file__).with_name("breakthrough_views.json")))


@pytest.mark.parametrize(
    ("idx", "move", "depth", "flag"),
    [
        (0, (46, 50), 3, 3),
        (1, (46, 45), 5, 3),
        (2, (50, 54), 4, 3),
        (3, (41, 40), 3, 1),
        (4, (57, 52), 3, 1),
    ],
)
def test_public_action_is_shared_across_armies_and_sides(idx, move, depth, flag):
    v, old = VIEWS[idx]
    assert finish.start(finisher.load("configs/finish113.json"), v, old) is None
    assert (-12 in v.board) == (idx == 1)
    info = bt.position(v)
    assert info[1] == flag and info[2][flag] == 1 << 12
    before = v.board
    plan = bt.start(v, old, WEIGHTS)
    assert plan and plan.move == move and plan.remaining == depth - 1
    assert v.board == before and bt.priority(v, info, WEIGHTS)[0] == move
    verify(v, old, plan, policy=lambda u, a: bt.start(u, a, WEIGHTS))


def test_hq_defender_survived_but_cannot_be_the_flag():
    v, old = VIEWS[2]
    assert v.board[1] == v.board[3] == -13
    assert v.history[59][:5] == (0, 0, 1, 2, 5)
    events = [x[:4] + x[5:] for x in v.history]
    earlier = reconstruct(opening(v), 0, events[0][0], events[:59])
    known = supported(Evidence(earlier.history))
    assert {j for j, r in known.items() if 12 in r} == {1, 3}
    assert 12 not in bt.position(v)[0][1]
    assert bt.start(v, old, WEIGHTS).move == (50, 54)


def test_cannot_take_a_revealed_rank_or_an_illegal_proposal():
    v, old = VIEWS[2]
    b = list(v.board)
    b[1] = -9
    with pytest.raises(ValueError, match="unmasked"):
        bt.start(replace(v, board=tuple(b)), old, WEIGHTS)
    with pytest.raises(ValueError, match="illegal"):
        bt.start(v, (0, 0), WEIGHTS)


def test_breakthrough_deadline_and_budget():
    v, old = VIEWS[4]
    info = bt.position(v)
    order = bt.priority(v, info, WEIGHTS)
    assert bt.search(v, info, order, [(3, 0)]) is None
    plan = bt.start(replace(v, quiet=67), old, WEIGHTS)
    assert plan.move == (57, 52)
    assert bt.start(replace(v, quiet=68), old, WEIGHTS) is None
    assert finish_line(v.board, info[2], v.quiet, 2, order, 12000)[0] is None
    with pytest.raises(ValueError, match="deadline"):
        audit(plan.previous, plan)


def test_every_reply_including_blockade():
    v, old = VIEWS[0]
    assert audit(v, bt.start(v, old, WEIGHTS)) == (
        1,
        7,
        47,
        {(3, "blocked"): 2, (5, "flag"): 39},
    )
    v, old = VIEWS[4]
    assert audit(v, bt.start(v, old, WEIGHTS)) == (10, 7, 46, {(5, "flag"): 380})


def test_player_keeps_a_committed_plan_and_rotates_only_public_events(monkeypatch):
    v, old = VIEWS[4]
    player = object.__new__(bt.BreakthroughPlayer)
    player.weights = WEIGHTS
    player.retry = False

    def baseline(self, own, side, first, events, pending):
        return rotate(old, side), pending

    monkeypatch.setattr(finish.FinishPlayer, "step", baseline)
    for side in (0, 1):
        events = [
            (p ^ side, *rotate((i, j), side), k, x, y)
            for p, i, j, k, _, x, y in v.history
        ]
        assert all(e[4:] == (-1, -1) for e in events)
        own = opening(v)[::-1] if side else opening(v)
        args = (own, side, events[0][0], events)
        move, plan = player.step(*args)
        assert move == rotate((57, 52), side)
        assert player.step(*args, pending=plan) == (rotate(old, side), plan)


def test_evaluation_prefixes_excluded_from_fitting():
    v, old = VIEWS[0]
    with pytest.raises(ValueError, match="split"):
        extract(({"initial": opening(v)}, "train"))
    r = {"own": opening(v)[30:], "events": [], "move": old, "depth": 3}
    for train in (True, False):
        with pytest.raises(ValueError, match="split"):
            list(examples([r], train))


def test_apparent_win_depends_on_which_hq_contains_the_flag():
    r = json.loads(Path(__file__).with_name("breakthrough_ambiguous.json").read_text())
    v = reconstruct([0] * 30 + r["own"], 0, r["events"][0][0], r["events"])
    assert bt.opportunity(v) and all(j not in (1, 3) for i, j in v.actions)
    assert {h for h, _ in worlds(v, 14)} == {1, 3}
    conditional = []
    for h in (1, 3):
        e = Evidence(v.history)
        e.options[e.at[h]] = {12}
        known = supported(e)
        masks = [sum(1 << r for r in known.get(i, ())) for i in range(60)]
        conditional.append(finish_line(v.board, masks, v.quiet, 3, [], 800)[0])
    assert conditional == [(5, 0), None]
    assert bt.position(v) is None
    assert bt.start(v, v.actions[0], WEIGHTS) is None


def test_retry_only_revisits_exhausted_depth():
    r = json.loads(Path(__file__).with_name("breakthrough_retry.json").read_text())
    v = reconstruct([0] * 30 + r["own"], 0, r["events"][0][0], r["events"])
    info = bt.position(v)
    costs = []
    order = bt.priority(v, info, WEIGHTS)
    assert bt.search(v, info, order, usage=costs) is None
    assert [c == b for c, (_, b) in zip(costs, bt.BUDGETS, strict=True)] == [
        False,
        False,
        True,
    ]
    usage = []
    plan = bt.search(v, info, order, retry=True, usage=usage)
    assert usage[:-1] == costs and 0 < usage[-1] < 12000
    assert plan == bt.search(v, info, []) and plan.move == tuple(r["move"])
    assert bt.start(v, v.actions[0], WEIGHTS, retry=True) == plan
    verify(
        v, v.actions[0], plan, policy=lambda u, a: bt.start(u, a, WEIGHTS, retry=True)
    )


def test_no_retry_after_primary_win_or_complete_failure():
    v, old = VIEWS[2]
    info = bt.position(v)
    order = bt.priority(v, info, WEIGHTS)
    costs = []
    p = bt.search(v, info, order, [(3, 800)], retry=True, usage=costs)
    assert p is None and len(costs) == 1 and costs[0] < 800
    costs = []
    p = bt.search(v, info, order, [(3, 1), (4, 4500)], retry=True, usage=costs)
    assert p == bt.start(v, old, WEIGHTS) and len(costs) == 2
