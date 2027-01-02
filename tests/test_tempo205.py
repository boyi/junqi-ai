"""Endgame replay, hidden-rank invariance and continuation boundaries."""

from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from junqi._engine import Game, moves

from junqi import challenge191
from junqi.envs.game import private_setup, rotate
from junqi.models.flag_signal import draws
from junqi.search import tempo205 as p
from junqi.search.reflection import action
from scripts import audit205, certificate204, certificate205, study205
from scripts.branch_audit import unchanged
from scripts.fresh198 import games, player
from scripts.partition_check import position

ROOT = Path(__file__).resolve().parents[1]
B, F, H = study205.case()
START = study205.view(B, F, H[:125])
TRADE = study205.view(B, F, H)
OLD = (7, 11)
RETURN = (5, 30)
TAKE = (34, 9)
CAMP = (7, 13)


@pytest.fixture(scope="module")
def base():
    if not all((ROOT / name).is_file() for name in challenge191.FILES):
        pytest.skip("requires frozen models")
    torch.set_num_threads(1)
    return player()


def test_staged_threat_is_conditional_and_cutoff_is_not_an_alarm():
    d = p.Defence(START)
    assert p.gap(d, OLD, budget=1) is None
    assert p.gap(d, OLD) is not None
    assert p.four.cover(d, OLD) is None
    assert p.four.cover(d, RETURN, budget=1) is None
    assert p.four.cover(d, RETURN)
    assert not p.four.screening(START, OLD)


def test_certify_redeployment_and_pair_without_using_the_enemys_army():
    plan = p.choose(START, OLD, p.State())
    assert plan.move == RETURN
    answers = plan.answers.copy()
    totals = Counter()
    certificate204.hold(position(START), plan.move, 4, totals, answers)
    assert not answers
    assert totals[4] == 17
    assert p.choose(TRADE, TAKE, p.State()) == CAMP
    totals.clear()
    certificate204.hold(position(TRADE), CAMP, 2, totals)
    assert totals[2] == 15
    legal = moves(p.after(list(TRADE.board), *CAMP), 0)
    assert TAKE in legal and (CAMP[1], TAKE[1]) in legal


@pytest.mark.parametrize("v,old", [(START, OLD), (TRADE, TAKE)])
def test_same_decision_across_seats_mirrors_and_enemy_assignments(v, old):
    choice = audit205.offer(v, old)
    # Use a matching army for this particular prefix, even when the original
    # opponent did not actually play this route.
    a = next(draws(v, 1, 20522))
    audit205.confirm(v, old, choice, a, F, H[: len(v.history)])
    assert choice is not None
    assert p.screening(p.mirror(v), action(old))


def test_jointly_possible_loss_even_when_the_target_is_removable():
    found = {key for key, _ in certificate205.witnesses()}
    assert len(found) == 14
    x, y, r, s = p.collapse(p.Defence(TRADE), TAKE, 7)
    assert y == 7 and (x, r, s) in found
    assert {a for a, _, _ in found} == {2, 6}
    # Two separately feasible identities cannot spend the same last division.
    e = p.Evidence(TRADE.history)
    assert 7 in e.options[e.at[9]] and 7 in e.options[e.at[2]]
    assert p.compatible(TRADE, e, {9: 7, 2: 7}) is None


def test_all_joint_witnesses_keep_the_same_shelter_move():
    for _, army in certificate205.witnesses():
        game = Game(army, F)
        for e in H:
            assert game.step(tuple(e[1:3])) == e
        assert game.step(CAMP)[3] == 0 and not game.is_terminal()
        assert p.choose(study205.view(army, F, H), TAKE, p.State()) == CAMP


def test_reject_unmasked_and_irrelevant_inputs():
    board = list(START.board)
    board[23] = -6
    with pytest.raises(ValueError, match="unmasked"):
        p.choose(replace(START, board=tuple(board)), OLD, p.State())
    with pytest.raises(ValueError, match="illegal"):
        p.choose(START, (7, 7), p.State())
    assert not p.screening(replace(START, quiet=62), OLD)
    assert not p.screening(START, RETURN)
    assert not p.screening(replace(START, history=()), OLD)
    with pytest.raises(ValueError):
        p.Player(None, "invalid")


def test_protect_existing_plans_and_handle_insufficient_budget(monkeypatch):
    class Fixed:
        actor = None

        def step(self, own, seat, f, h, pending):
            return rotate(OLD, seat), p.State()

    bot = p.Player(Fixed())
    for args in unchanged(START, B, F, H[:125]):
        assert bot.step(*args, p.State(base=object()))[0] == rotate(OLD, args[1])
    monkeypatch.setattr(p, "coverage_status", lambda *args: None)
    assert p.choose(START, OLD, p.State()) is None
    assert p.choose(TRADE, TAKE, p.State()) is None


def test_automatic_four_turn_cover_and_counterattack(base):
    army = list(draws(START, 12, 31204126))[10]
    for seat in (0, 1):
        b, f, h = games.orient(army, F, H, seat)
        own = private_setup(b, seat)
        bot = p.Player(base)
        a, plan = bot.step(own, seat, f, h[:125])
        assert a == rotate(RETURN, seat) and isinstance(plan, p.four.Plan)
        a, checkpoint = bot.step(own, seat, f, h[:127], plan)
        assert a == rotate((30, 34), seat)
        assert checkpoint.remaining.depth == 2
        a, last = bot.step(own, seat, f, h, checkpoint)
        assert a == rotate(CAMP, seat)
        assert isinstance(last, p.four.Cover) and last.depth == 1
        with pytest.raises(ValueError, match="different defence history"):
            bot.step(own, seat, f, h[:125], checkpoint)
        assert p.Player(base, "once").step(own, seat, f, h[:125]) == (
            rotate(RETURN, seat),
            p.State(),
        )


def test_paired_fork_reproduces_realized_trade_and_blockade(base):
    job = list(study205.schedule())[11]
    lines = study205.run(job)["results"]
    assert lines["base"]["score"] == 0
    assert lines["once"]["tail"][4][1:4] == [34, 9, 3]
    assert lines["hold"]["ending"] == "blocked" and lines["hold"]["score"] == 0
    assert lines["pair"]["tail"][4][1:4] == [7, 13, 0]
    assert lines["pair"]["score"] == 1 and lines["pair"]["ending"] == "flag"


def test_keep_existing_defenders_and_a_lone_attacker():
    import json

    from scripts import fresh202, fresh204

    post, single, _ = json.loads((ROOT / "tests/tempo205.json").read_text())
    _, b, f = list(fresh202.openings(fresh204.SEED))[42]
    _, army, t, prefix = list(study205.schedule())[21]
    for a, first, h, original, recall in (
        (b, f, post, (10, 11), (10, 50)),
        (army, t, prefix + single, (9, 7), (9, 34)),
    ):
        v = study205.view(a, first, h)
        assert not p.vacant(v)
        assert not p.vacant(p.mirror(v))
        assert p.choose(v, original, p.State()).move == recall

        class Fixed:
            actor = None

            def step(self, own, seat, f, h, pending, move=original):
                return rotate(move, seat), p.State()

        for args in unchanged(v, a, first, h):
            seat = args[1]
            assert p.Player(Fixed()).step(*args) == (rotate(original, seat), p.State())
            assert p.Player(Fixed(), "pair").step(*args)[0] == rotate(recall, seat)


def test_an_actual_win_can_still_have_an_immediate_counterexample():
    import json
    from itertools import product

    _, _, tail = json.loads((ROOT / "tests/tempo205.json").read_text())
    _, army, f, prefix = list(study205.schedule())[13]
    h = prefix + tail
    v = study205.view(army, f, h)
    e = p.Evidence(v.history)
    d = p.Defence(v)
    statuses = []
    for i, j in product(d.guard.known[5], d.guard.known[29]):
        b = p.compatible(v, e, {5: i, 29: j})
        if b is None:
            continue
        assert len(list(unchanged(v, b, f, h))) == 2
        game = Game(b, f)
        for event in h:
            assert game.step(tuple(event[1:3])) == event
        game.step((10, 5))
        game.step((29, 9))
        statuses.append(game.result())
    assert len(statuses) == 47 and statuses.count((1, "blocked")) == 7
    assert p.collapse(d, (10, 5), 9)
    game = Game(army, f)
    for event in h:
        assert game.step(tuple(event[1:3])) == event
    assert game.step((10, 5))[3] == 3
    assert game.step((29, 9))[3] == 2 and not game.is_terminal()


def test_last_cohort_excludes_previous_live_positions():
    jobs = list(study205.schedule())
    seen = {study205.position(a, f, prefix) for _, a, f, prefix in jobs[:45]}
    check = [study205.position(a, f, prefix) for _, a, f, prefix in jobs[45:]]
    assert len(check) == len(set(check)) == 24 and seen.isdisjoint(check)
    assert all(study205.view(a, f, prefix) == START for _, a, f, prefix in jobs)


def test_earlier_archive_diagnostics_recognize_the_trade_and_its_reflection():
    from scripts import refuge205, transfer205

    for v, old in ((TRADE, TAKE), (p.mirror(TRADE), action(TAKE))):
        counts = Counter()
        assert transfer205.examine(v, old, counts)
        assert counts == Counter(trade_possible=1, witness=1, can_shelter=1, double=1)
        new = refuge205.propose(v, old)
        assert new in v.actions and new[0] != old[0] and new[1] in p.CAMPS
    assert action(new) == refuge205.propose(TRADE, TAKE)
    assert refuge205.propose(START, OLD) is None


@pytest.mark.parametrize(
    "idx,decisions,trade,quiet,count",
    [
        (12, [(5, 30), (23, 29), (30, 34), (2, 7)], (34, 29), (34, 31), 0),
        (
            23,
            [(5, 30), (23, 27), (7, 11), (27, 29), (30, 34), (0, 5)],
            (11, 5),
            (11, 7),
            11,
        ),
    ],
)
def test_limits_of_the_fixed_defence_horizon(idx, decisions, trade, quiet, count):
    key, army, first, h = list(study205.schedule())[44 + idx]
    assert key == ("check", idx)
    game = Game(army, first)
    for event in h:
        assert game.step(tuple(event[1:3])) == event
    prefix = h + [game.step(m) for m in decisions]
    v = study205.view(army, first, prefix)
    assert len(list(unchanged(v, army, first, prefix))) == 2
    d = p.Defence(v)

    def holds(m, n):
        return p.coverage_status(v.board, d.masks, v.quiet, m, n, 65000)

    assert holds(trade, 1) is False
    assert holds(quiet, 2) is True
    deep = {m: holds(m, 3) for m in v.actions}
    assert None not in deep.values() and sum(deep.values()) == count
    if idx == 23:
        assert deep[(34, 29)] and p.collapse(d, trade, 34)
