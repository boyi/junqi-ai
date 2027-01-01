"""Masked commander exchanges, reachable targets, and matched continuations."""

from dataclasses import replace
from random import Random
from types import SimpleNamespace

import pytest
import torch

from junqi.envs.game import private_setup, reconstruct, rotate
from junqi.search import advance140, proven_rescue
from junqi.search import attack_cost as cost
from junqi.search import response_cost as response
from junqi.search.evidence import ORIGINS, Evidence
from junqi.search.guard import Guard
from junqi.search.sampling import Sampler, opening
from scripts import cost_stress as stress
from scripts import cost_trial as trial
from scripts.branch_audit import unchanged


def position(name):
    r = stress.cases()[name]
    own, _, f, h = stress.inputs(r)
    v = reconstruct(own, 0, f, h)
    return v, f, h, tuple(r["old"]), tuple(r["new"])


def army(v, seed):
    b = opening(v)
    ranks = Sampler(Evidence(v.history), [[1.0] * 12 for _ in ORIGINS]).draw(
        Random(seed)
    )
    for i, r in ranks.items():
        b[i] = -r
    return b


def fake(old):
    return SimpleNamespace(
        actor=SimpleNamespace(
            search=SimpleNamespace(distribution=lambda *_: torch.ones(25, 12))
        ),
        step=lambda _, s, *args: (rotate(old, s), advance140.State()),
    )


@pytest.mark.parametrize(
    "case,attacker,target,rank,counter",
    [("163b-1", 18, 22, 6, 29), ("163-89", 46, 5, 5, 48), ("163-93", 32, 26, 7, 36)],
)
def test_preserve_attacking_officer_across_seats(
    case, attacker, target, rank, counter, monkeypatch
):
    v, f, h, old, new = position(case)
    g = Guard(v, Evidence(v.history))
    assert (attacker, target) in cost.contacts(g, old) - cost.contacts(g, new)
    assert (counter, attacker) in cost.counters(g, new) - cost.counters(g, old)
    assert cost.at_stake(g, old) == rank
    assert cost.select(v, g, old, [new]) is None
    monkeypatch.setattr(
        proven_rescue, "neural_prior", lambda a, u: [float(m == new) for m in u.actions]
    )
    base = fake(old)
    bot = cost.Player(base)
    for seed in range(3):
        for args in unchanged(v, army(v, seed), f, h):
            assert trial.pursuit_trap.Combined(base).step(*args)[0] == rotate(
                new, args[1]
            )
            assert bot.step(*args) == (rotate(old, args[1]), advance140.State())


def test_cannot_revert_through_a_failed_defence():
    v, _, _, old, new = position("163b-31")
    g = Guard(v, Evidence(v.history))
    assert cost.expensive(g, old, new, cost.contacts(g, old) - cost.contacts(g, new))
    assert cost.select(v, g, old, [new]) == new
    other = (54, 48)
    assert cost.contacts(g, old) <= cost.contacts(g, other)
    assert cost.select(v, g, old, [new, other]) == other
    assert cost.Veto.choose(v, g, old, [new, other]) == new


@pytest.mark.parametrize("key", ["163b-100", "163b-106"])
def test_possible_trade_alone_does_not_veto_rescue(key):
    v, _, _, m, a = position(key)
    g = Guard(v, Evidence(v.history))
    assert cost.counters(g, a) - cost.counters(g, m)
    assert not cost.contacts(g, m) - cost.contacts(g, a)
    assert cost.select(v, g, m, [a]) == a


def test_same_piece_even_if_another_piece_moves():
    assert cost.origin(9, (18, 19)) == 9
    assert cost.origin(19, (18, 19)) == 18


def test_shortlist_cannot_restore_a_rejected_move():
    moves = [(7, 6), (4, 9), (7, 8)]
    args = (
        SimpleNamespace(actions=moves),
        None,
        (1, 2),
        moves,
        set(moves[:2]),
        [0.2, 0.2, 0.6],
    )
    assert proven_rescue.choose(*args, None) == moves[0]
    with pytest.raises(ValueError, match="outside"):
        proven_rescue.choose(*args, lambda *_: moves[-1])


def test_rejects_unmasked_or_wrong_observation():
    v, _f, _h, m, a = position("163b-1")
    b = army(v, 0)
    board = list(v.board)
    board[board.index(-13)] = -5
    bad = replace(v, board=tuple(board))
    with pytest.raises(ValueError, match="unmasked"):
        cost.select(bad, Guard(v, Evidence(v.history)), m, [a])
    with pytest.raises(ValueError, match="unmasked"):
        response.removed(None, bad, b, m)
    with pytest.raises(ValueError, match="wrong observation"):
        response.removed(None, replace(v, quiet=v.quiet + 1), b, m)


def test_predictions_are_based_on_the_opponents_observation_only():
    v, f, h, _m, a = position("163b-1")
    b = army(v, 1)

    def step(own, s, first, events):
        assert s == 1 and first == f and own == private_setup(b, 1)
        assert [list(e) for e in events[:-1]] == h
        assert tuple(events[-1][1:3]) == a
        w = reconstruct(own, 1, f, events)
        assert all(x >= 0 or x in (-12, -13) for x in w.board)
        assert rotate((29, 19), 1) in w.actions
        return (29, 19), None

    assert response.removed(SimpleNamespace(step=step), v, b, a) == 18


@pytest.mark.parametrize(
    "n,m,keep", [(0, 0, False), (4, 0, True), (4, 4, False), (1, 2, False)]
)
def test_played_retaliation_breaks_ties_in_favor_of_rescue(n, m, keep, monkeypatch):
    v, _, _, a, b = position("163-93")
    g = Guard(v, Evidence(v.history))

    def counts(base, u, owners, x, y):
        assert (u, owners, x, y) == (v, {32}, b, a)
        return n, m

    monkeypatch.setattr(response, "counts", counts)
    assert response.Player(fake(a)).choose(v, g, a, [b]) == (None if keep else b)


def test_plan_survives_and_new_one_is_not_discarded(monkeypatch):
    v, f, h, m, _ = position("163b-1")
    base = fake(m)
    bot = cost.Player(base)
    bot.change = lambda *_: pytest.fail("blocked decision")
    state = advance140.State(warned=True)
    assert bot.step(opening(v), 0, f, h, state)[0] == m
    base.step = lambda *_: (m, state)
    assert bot.step(opening(v), 0, f, h) == (m, state)


def test_fork_restores_a_public_prefix_in_either_seat():
    v, f, h, m, _ = position("163-89")

    def step(own, s, first, events, pending):
        w = reconstruct(own, s, first, events)
        return rotate(w.actions[0], s), None

    line, y = stress.play(SimpleNamespace(step=step), army(v, 1), f, h, m)
    assert tuple(line[0][1:3]) == m and y in (0, 0.5, 1)


@pytest.mark.parametrize(
    "bad", [{"score": 0}, {"edits": []}, {"suffix": []}, {"blocked": False}]
)
def test_no_partially_recorded_result(bad):
    g = {"events": [], "score": 0.5, "group": "164", "first": 1, "side": 0, "game": 1}
    row = {k: g[k] for k in trial.KEYS}
    assert trial.line(g, row) == ([], 0.5)
    with pytest.raises(ValueError):
        trial.line(g, {**row, **bad})


def chase_case():
    import json
    from pathlib import Path

    r = json.loads(Path(__file__).with_name("cost_pursuit.json").read_text())
    own, _, f, h = stress.inputs(r)
    return reconstruct(own, 0, f, h), f, h, tuple(r["old"]), tuple(r["new"])


def test_chase_before_losing_every_quiet_exit(monkeypatch):
    from junqi.search import cover_cost, exit_cost
    from junqi.search.clean_capture import conceded

    v, f, h, m, a = chase_case()
    g = Guard(v, Evidence(v.history))
    threats = trial.pursuit_trap.traps(g, m)
    assert threats == {(45, 30)}
    assert not conceded(g, m)
    assert not trial.pursuit_trap.traps(g, a)
    assert cover_cost.cover(v, g, m, [a]) is None
    prefix = h + [[0, *m, 0, -1, -1], [1, 45, 30, 0, -1, -1]]
    u = reconstruct(opening(v), 0, f, prefix)
    z = Guard(u, Evidence(u.history))
    quiet = [q for q in u.actions if not u.board[q[1]]]
    assert quiet and all(conceded(z, q) for q in quiet)
    from scripts.cost_totals import exits

    metrics = exits(u, (16, 11))
    assert metrics["both_no_exit"] and not metrics["both_screened"]

    def step(own, s, first, events, pending):
        assert s == 0 and own == opening(v) and first == f
        assert [list(e) for e in events[:-2]] == h
        assert tuple(events[-1][1:3]) == (45, 30)
        assert (16, 11) in reconstruct(own, s, first, events).actions
        return (16, 11), advance140.State()

    base = fake(m)
    monkeypatch.setattr(
        proven_rescue, "neural_prior", lambda _, u: [1.0] * len(u.actions)
    )
    base.step = step
    assert not exit_cost.follow(base, v, m, (45, 30))
    assert exit_cost.follow(base, v, a, (45, 30))
    assert exit_cost.plan(base, v, g, m, [a]) == a
    # Ignoring an active plan would falsely count an exit we will never use.
    base.step = lambda *_: ((16, 11), advance140.State(early=True))
    assert not exit_cost.follow(base, v, a, (45, 30))


def test_pursuit_is_checked_from_each_same_private_view(monkeypatch):
    from junqi.search import exit_cost

    v, f, h, m, a = chase_case()

    def follow(base, u, q, reply):
        assert u == v and reply == (45, 30)
        return q == a

    monkeypatch.setattr(exit_cost, "follow", follow)
    for k in range(3):
        for args in unchanged(v, army(v, k), f, h):
            w = reconstruct(*args)
            g = Guard(w, Evidence(w.history))
            assert exit_cost.plan(None, w, g, m, [a]) == a


@pytest.mark.parametrize("bad", [(), ((14, 15), (14, 15))])
def test_requires_paired_legal_quiet_moves(bad):
    v, _, _, m, _ = position("163-89")
    with pytest.raises(ValueError):
        response.counts(None, v, {m[0]}, m, m if not bad else bad[0])


def test_paired_worlds_match_and_only_losses_of_the_named_piece_count(monkeypatch):
    v, _, _, m, a = position("163-89")
    worlds = list(range(response.DRAWS))
    monkeypatch.setattr(response.paired_reserve, "sample", lambda *args, **kw: worlds)
    seen = []

    def remove(base, u, b, move):
        assert u == v
        seen.append((move, b))
        return 46 if move == a and b % 2 else 53

    monkeypatch.setattr(response, "removed", remove)
    bot = SimpleNamespace(actor=None, base=SimpleNamespace(nets=None))
    assert response.counts(bot, v, {46}, a, m) == (6, 0)
    assert seen == [(q, b) for q in (a, m) for b in worlds]


def test_trajectory_score_reverified_on_forced_suffix():
    v, f, h, m, a = position("163b-1")
    b = army(v, 1)

    def step(own, s, first, events, pending):
        return rotate(reconstruct(own, s, first, events).actions[0], s), None

    line, y = stress.play(SimpleNamespace(step=step), b, f, h, m)
    g = {"board": b, "events": h + [[0, *a, 0, -1, -1]], "first": f}
    r = {"edits": [(len(h), a, m)], "suffix": line, "score": y}
    assert trial.line(g, r) == (h + line, y)
    with pytest.raises(ValueError, match="wrong result"):
        trial.line(g, {**r, "score": y + 1})
    with pytest.raises(ValueError, match="wrong branch"):
        trial.line(g, {**r, "edits": r["edits"] * 2})


def test_no_reply_is_a_loss_not_an_escape(monkeypatch):
    from junqi.search import exit_cost

    v, _, _, m, _ = chase_case()
    monkeypatch.setattr(exit_cost, "reconstruct", lambda *_: replace(v, actions=()))
    assert not exit_cost.follow(None, v, m, (45, 30))


@pytest.mark.parametrize(
    "ranks,exposed", [({1, 7}, False), ({7, 8}, True), ({10}, True), ({11, 12}, False)]
)
def test_bomb_and_equal_rank_counters(ranks, exposed):
    b = [0] * 60
    b[30], b[32] = -min(ranks), 8
    g = SimpleNamespace(possible=b, known={30: ranks})
    assert ((30, 32) in cost.counters(g, (32, 31))) == exposed


def test_counter_options_on_a_masked_replay():
    from scripts.cost_totals import grade

    v, f, h, m, _ = position("163b-1")
    b = army(v, 1)

    def step(own, s, first, events, pending):
        return rotate(reconstruct(own, s, first, events).actions[0], s), None

    suffix, _ = stress.play(SimpleNamespace(step=step), b, f, h, m)
    g = {"board": b, "first": f}
    line = h + suffix
    a = grade(g, line)
    assert a["quiet"] == sum(not e[0] and not e[3] for e in line[:-1])
    assert a["flag"] == int(line[-1][0] == 0 and line[-1][3] == 4)
    assert 0 <= a["both_taken"] <= a["ours_taken"] <= a["true_taken"] <= a["true"]


@pytest.mark.parametrize(
    "reply,own,expected",
    [
        ([1, 44, 43, 0], [0, 2, 3, 0], True),
        ([1, 45, 44, 0], [0, 2, 3, 0], False),
        ([1, 44, 43, 0], [0, 2, 45, 1], False),
        ([1, 44, 43, 0], [0, 2, 45, 2], True),
    ],
)
def test_delayed_chase_tracks_origin(reply, own, expected):
    from scripts.cost_chases import chosen, delayed

    h = [[0, 4, 9, 0], reply, own, [1, 45, 30, 0]]
    assert not chosen(h, 0, {(45, 30)})
    assert chosen(h, 2, {(45, 30)})
    assert delayed(h, 0, {(45, 30)}) == expected
