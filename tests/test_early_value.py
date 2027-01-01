"""Check the information boundary at a fork, at simulated leaves and in reports."""

from dataclasses import replace
from types import SimpleNamespace
from zlib import crc32

import pytest
import torch
from test_attack_cost import army, fake
from test_reflection import NONE, OFFER, A, B, bomb_case, position

from junqi.envs.game import reconstruct, rotate
from junqi.models import early_value as value
from junqi.search import advance140, balanced, early, matched, tree
from junqi.search import opening_vote as vote
from junqi.search.reflection import action, flip
from scripts import early_fit as fit
from scripts import early_order as order
from scripts import early_predict, early_shadow
from scripts import early_report as report
from scripts import reflection_chase as chase
from scripts.branch_audit import unchanged


def test_values_are_masked_and_invariant_to_reflection_and_physical_seat():
    own, h = bomb_case()
    for k in (4, 8, 12):
        v = reconstruct(own, 0, 0, h[:k])
        x = value.features(v)
        assert len(x) == 56 and x == value.features(vote.mirror(v))
        for b in (army(v, i) for i in range(3)):
            for args in unchanged(v, b, 0, h[:k]):
                assert value.features(reconstruct(*args)) == x
        i = v.board.index(-13)
        bad = replace(v, board=v.board[:i] + (-1,) + v.board[i + 1 :])
        with pytest.raises(ValueError, match="unmasked"):
            value.features(bad)


def test_training_data_use_only_the_first_four_and_eight_plies():
    own, h = bomb_case()
    v = reconstruct(own, 0, 0, h)

    def data(seed):
        return {"board": army(v, seed), "first": 0, "events": h, "score": 0.5}

    g = data(0)
    assert list(fit.samples(g)) == list(fit.samples(data(1)))
    assert len(list(fit.samples(g))) == 2
    # Future actions cannot change an earlier input.
    assert list(fit.samples(dict(g, events=h[:8]))) == list(fit.samples(g))[:1]
    assert list(fit.samples(g, value.LATER)) == []


def test_held_out_games_cannot_enter_training(monkeypatch):
    rows = [{"group": "172"}]
    monkeypatch.setattr(fit.games, "stream", lambda _: rows)
    with pytest.raises(ValueError, match="eligible"):
        list(fit.records([None]))
    with pytest.raises(ValueError, match="held-out"):
        rows[0]["group"] = "171"
        list(report.roles(None))


def test_model_file_requires_the_expected_cohort_and_a_valid_time_window(tmp_path):
    with pytest.raises(ValueError):
        value.EarlyValue(56, (5, 9))
    path = tmp_path / "trial"
    d = {
        "groups": ("173",),
        "duration": 8,
        "bank": {},
        "steps": value.LATER,
        "models": [value.EarlyValue(56).state_dict()] * 4,
    }
    torch.save(d, path)
    with pytest.raises(ValueError, match="cohort"):
        fit.load(path)
    d["groups"] = fit.COHORTS
    torch.save(d, path)
    assert fit.load(path)[0][0].steps == value.LATER
    d["models"][0]["scale"][0] = 0
    torch.save(d, path)
    with pytest.raises(ValueError, match="invalid"):
        fit.load(path)


def test_bank_tests_action_and_casualty_constraints_then_fills_from_baseline():
    v = position()
    good = army(v, 0)
    wrong = army(v, 1)
    at = next(i for i, r in enumerate(wrong[:30]) if r == -2 and i not in (1, 3))
    wrong[at], wrong[27] = wrong[27], wrong[at]
    fallback = [army(v, k) for k in range(2, 5)]
    pool = {
        tuple(good[:30]): (27, 32),
        tuple(wrong[:30]): (27, 32),
        tuple(army(v, 5)[:30]): (25, 30),
    }
    bank = early.Bank(pool)
    draws = bank.draw(v, len(fallback))
    assert draws == [good]
    assert bank.draw(v, len(fallback)) == draws
    assert len(list(matched.starts(v, A, B, draws))) == 2 * len(draws)
    with pytest.raises(ValueError, match="opening turn"):
        bank.draw(reconstruct(*turn_four()), len(fallback))


def turn_four():
    own, h = bomb_case()
    return own, 0, 0, h[:4]


def test_bank_does_not_collapse_to_a_repeated_single_identity():
    v = position()
    bank = early.Bank({tuple(army(v, i)[:30]): (27, 32) for i in range(12)})
    draws = bank.draw(v, 8)
    assert len({tuple(b) for b in draws}) == 8
    assert all(b[30:] == list(chase.OWN) for b in draws)
    with pytest.raises(ValueError):
        early.Bank({(1,): (27, 32)})


@pytest.mark.parametrize("steps", [value.STEPS, value.LATER])
def test_live_rollout_reads_only_the_acting_view_and_terminal_rewards(
    monkeypatch, steps
):
    class Sim:
        def __init__(self, end):
            self.k = 1
            self.end = end
            self.game = self

        def is_terminal(self):
            return self.k >= self.end

        def get_rewards(self):
            assert self.is_terminal()
            return [1, -1]

        def decision(self):
            assert not self.is_terminal() and self.k % 2 == 0
            return self.k

    sims = [Sim(3), Sim(40)]

    def advance(actor, xs):
        for s in xs:
            if not s.is_terminal():
                s.k += 1
                assert actor == ("reply" if s.k <= 3 else engine)

    read = []

    def predict(models, views):
        assert len(views) == 1
        read.extend(views)
        return [0.25]

    def forbidden(*args):
        pytest.fail("must not run full-state critic during play")

    engine = SimpleNamespace(search=SimpleNamespace(replies="reply"))
    monkeypatch.setattr(early.matched, "starts", lambda *args: sims)
    monkeypatch.setattr(early.paired, "advance", advance)
    monkeypatch.setattr(early, "predict", predict)
    monkeypatch.setattr(early.horizon, "estimate", forbidden)
    scores, old, lines = early.rollout(
        engine, [SimpleNamespace(steps=steps)], None, (A, B), [], False
    )
    assert scores == (-0.75, -0.75) and not old and not lines
    assert tuple(read) == steps


def test_forecast_maps_both_orientations_and_responses_to_the_same_origin(monkeypatch):
    v = position()
    b = army(v, 0)

    def draws(base, x, y, bank):
        return [b], 1

    def rollout(actor, models, z, moves, boards, audit):
        assert audit
        a, c = moves
        return (0.1, 0.3), (-0.1, 0.2), (((0, *a, 0, -1, -1),), ((0, *c, 0, -1, -1),))

    monkeypatch.setattr(early, "draws", draws)
    monkeypatch.setattr(early, "rollout", rollout)
    left = early.forecast(fake(A), [], None, v, (A, B), audit=True)
    right = early.forecast(
        fake(A), [], None, vote.mirror(v), (action(A), action(B)), audit=True
    )
    assert left.public == right.public and left.original == right.original
    for result, m in ((left, A), (right, action(A))):
        assert all(p[0][1:3] == m for p in result.replies[0])


@pytest.mark.parametrize("gain,expected", [(0.1, B), (0, A), (-0.1, A)])
def test_current_action_does_not_depend_on_hypothetical_opponent_or_seat(
    monkeypatch, gain, expected
):
    v = position()

    def inspect(base, u, old, state):
        assert u == v and old == A and state == NONE
        return OFFER, "offer"

    def forecast(base, models, bank, u, moves):
        assert u == v and moves == (A, B)
        return SimpleNamespace(public=((gain, 0), (0, 0)))

    monkeypatch.setattr(vote, "inspect", inspect)
    monkeypatch.setattr(early, "forecast", forecast)
    player = early.Player(fake(A), [], None)
    for seed in range(3):
        for args in unchanged(v, army(v, seed), 1, [chase.EVENT]):
            assert player.step(*args) == (rotate(expected, args[1]), NONE)


def test_never_overrides_a_continuation(monkeypatch):
    monkeypatch.setattr(vote, "inspect", lambda *_: pytest.fail("outside opening"))
    base = fake(A)
    player = early.Player(base, [], None)
    pending = advance140.State(warned=True)
    assert player.step([], 0, 0, [], pending) == (A, NONE)
    assert player.step(*turn_four()) == (A, NONE)
    base.step = lambda *_: (B, pending)
    assert player.step([], 0, 0, []) == (B, pending)


def test_response_requires_matching_public_outcome_before_scoring_the_reply():
    e = [0, *A, 1, -1, -1]
    other = [0, *A, 3, -1, -1]
    reply = [1, 27, 32, 1, -1, -1]
    miss = [1, 25, 30, 1, -1, -1]
    lines = [[e, reply]] * 12 + [[e, miss]] * 4 + [[other, miss]] * 16
    assert report.response(lines, [e, reply], A) == {
        "matched": 0.5,
        "joint": 0.375,
        "hit": True,
        "mass": 0.75,
    }
    with pytest.raises(ValueError):
        report.response(lines[:-1], [e, reply], A)
    with pytest.raises(ValueError):
        report.response(lines, [e, reply], B)


def test_observed_prefix_cannot_supply_a_move_or_target_to_a_forecast(monkeypatch):
    own, h = bomb_case()

    def predict(base, models, bank, setup, f, prefix):
        assert setup == own and f == 0 and prefix == []
        return {"old": tuple(h[0][1:3]), "move": B}

    monkeypatch.setattr(early_predict, "predict", predict)
    monkeypatch.setattr(early_shadow, "predict", lambda models, v: [0.5])
    x = early_shadow.observed(
        fake(A), [SimpleNamespace(steps=value.STEPS)], None, own, 0, h, 1
    )
    assert x["match"] == 0 and x["base_match"] == x["changed"] == 1
    assert all(type(v) in (int, float) for v in x.values())


def test_seed_diagnostic_replaces_only_the_current_root_and_restores_on_failure():
    v = position()
    orig = (tree.crc32, balanced.crc32)
    raw = order.prefix(v) + b")suffix"

    def fail(*args):
        assert tree.crc32(raw) == crc32(b"common)suffix")
        assert tree.crc32(b"other") == crc32(b"other")
        assert balanced.crc32(raw) == crc32(raw)
        raise ValueError("stop")

    with pytest.raises(ValueError, match="stop"):
        order.probe(SimpleNamespace(step=fail), [], None, v, b"common", ("tree",))
    assert (tree.crc32, balanced.crc32) == orig


def test_use_neural_fallback_only_for_unfilled_slots(monkeypatch):
    v = position()
    u = vote.mirror(v)
    left = army(v, 0)
    right = list(flip(army(v, 1)))
    engine = SimpleNamespace(actor=None, base=SimpleNamespace(nets=None))
    calls = []

    def fill(actor, nets, z, *, count, seed):
        calls.append(z)
        return [right for _ in range(count)]

    def draw(z, n):
        if z == v:
            return [left] * n
        assert z == u
        return [list(flip(left))]

    monkeypatch.setattr(early.paired_reserve, "sample", fill)
    x, num = early.draws(engine, v, u, SimpleNamespace(draw=draw))
    assert calls == [u] and num == vote.COUNT + 1
    assert x == [left] * num + [list(flip(right))] * (2 * vote.COUNT - num)


def test_original_critic_policy_never_needs_public_model(monkeypatch):
    v = position()
    monkeypatch.setattr(vote, "inspect", lambda *_: (OFFER, "offer"))
    monkeypatch.setattr(
        early,
        "forecast",
        lambda base, models, *args: (
            SimpleNamespace(original=((0, 0), (1, 0)))
            if models is None
            else pytest.fail("wrong head")
        ),
    )
    player = early.Player(fake(A), None, object())
    assert player.step([0] * 30 + list(chase.OWN), 0, 1, [chase.EVENT]) == (B, NONE)
    with pytest.raises(ValueError, match="both critics"):
        early.rollout(None, None, v, (A, B), [], True)


def test_game_26_transposition_keeps_two_ordered_histories():
    from scripts import early_resolve as case

    left, right = case.ORDERS
    x, y = (reconstruct(case.OWN, 0, 0, h) for h in case.ORDERS)
    assert x.history != y.history and replace(x, history=y.history) == y
    assert value.features(x) == value.features(y)
    assert set(case.MOVES) <= set(x.actions)
    assert order.rejoin(
        case.OWN, 0, left + [[0, 35, 25, 0, -1, -1]], right + [[0, 32, 27, 1, -1, -1]]
    ) == ([6], 6)
    assert order.prefix(x) != order.prefix(y)
    assert order.rejoin(case.OWN, 0, left, right) == ([], None)


@pytest.mark.parametrize("side", [0, 1])
def test_same_hypothetical_armies_support_26_in_either_order_and_seat(side):
    from junqi._engine import Game

    from junqi.challenge119 import reverse
    from junqi.envs.game import private_setup
    from scripts import early_resolve as case

    v = reconstruct(case.OWN, 0, 0, case.ORDERS[0])
    worlds = [army(v, seed) for seed in range(2)]
    assert len(list(case.jobs(worlds))) == 8
    for initial in worlds:
        board = [-r for r in reversed(initial)] if side else initial
        for h in case.ORDERS:
            for m in case.MOVES:
                start = case.Start(fake(A), h, m)
                game = Game(board, side)
                raw = []
                for _ in range(7):
                    turn = game.current_player()
                    a, state = start.step(private_setup(board, turn), turn, side, raw)
                    assert state is None
                    raw.append(game.step(a))
                played = [list(reverse(e)) for e in raw] if side else raw
                assert played[:6] == h and tuple(played[6][1:3]) == m


def test_all_unchanged_roles_count_and_key_mismatch_is_an_error():
    g = {
        "group": "172",
        "game": 1,
        "side": 0,
        "first": 0,
        "events": [[0, *A, 0, -1, -1]],
        "score": 1,
        "board": [0] * 60,
    }
    p = {
        "key": ["172", 1, 0, 0],
        "prefix": [],
        "reason": "agree",
        "old": list(A),
        "seconds": [0.0, 0.0],
    }
    models = [SimpleNamespace(steps=value.STEPS)]
    out = report.audit(models, g, p, p, set())
    assert all(out["scores"][k] == 1 for k in report.METHODS)
    for changes in (
        {"key": ["172", 1, 1, 0]},
        {"reason": "split"},
        {"move": B},
        {"steps": list(value.LATER)},
    ):
        with pytest.raises(ValueError):
            report.audit(models, g, p, dict(p, **changes), set())


def test_realized_score_is_not_consulted_before_terminal(monkeypatch):
    own, h = bomb_case()
    models = [SimpleNamespace(steps=value.STEPS)]

    def evaluate(m, views):
        assert m == models
        assert views[0] == reconstruct(own, 0, 0, h[: len(views[0].history)])
        return [0.25]

    monkeypatch.setattr(report, "predict", evaluate)
    assert report.played(models, own, 0, h, 1) == [0.25, 0.25]
    assert report.played(models, own, 0, h, 0) == [0.25, 0.25]
    assert report.played(models, own, 0, h[:8], 0.5) == [0.25, 0.5]


def test_late_quality_excludes_observed_terminal_results():
    from scripts.early_compare import quality

    a = {
        "steps": value.LATER,
        "terminal": [1, 0],
        "realized": [[0.75, 1], [0.25, 0.25]],
        "remaining": [18, 42],
        "predictions": {"played": [-0.5, -0.75], "both": [0.1, -0.1]},
    }
    assert quality([a], 0) == {
        "ended": 0,
        "open": 2,
        "errors": [0.0625, 0.25],
        "decisions": 1,
        "realized": 1,
        "simulated": 0,
    }
    assert quality([a], 1) == {
        "ended": 1,
        "open": 1,
        "errors": [0.0625, 0.25],
        "decisions": 0,
        "realized": 0,
        "simulated": 0,
    }
    assert quality([dict(a, remaining=[4, 16])], 1)["errors"] == []


def test_cross_check_rejects_changed_fixed_draws_or_bank_action():
    from scripts.early_compare import align

    a = {
        "key": ["172", 9, 0, 1],
        "scores": dict.fromkeys(["base", "paired", "bank"], 0),
        "moves": dict.fromkeys(["base", "leader", "revision", "paired", "bank"], A),
        "archived": 12,
        "responses": {"legacy": []},
    }
    check = {"key": a["key"], "archived": 12, "bank": list(A)}
    assert align([a], [a], [check]) == 1
    with pytest.raises(ValueError, match="standalone"):
        align([a], [a], [dict(check, bank=B)])
    with pytest.raises(ValueError, match="episodes"):
        align([a], [dict(a, responses={})], [check])
    with pytest.raises(ValueError):
        align([a], [a], [])
