"""Private information boundaries, credit assignment and matched-army checks."""

import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from junqi.challenge119 import reverse
from junqi.envs.game import reconstruct
from junqi.models import regroup_value as model
from junqi.search.tree import Simulation
from scripts import fit_worlds as fit
from scripts import world_belief as belief
from scripts import world_control as control
from scripts import world_games as games
from scripts import world_order as order
from scripts import world_study as study
from scripts import worlds128_eval as evaluation
from scripts.assault_games import BASE, BELIEF

LOCAL = pytest.mark.skipif(
    not (BASE.exists() and BELIEF.exists()), reason="local assets"
)

# Private half, initiative, public prefix, paired actions, carried intention.
# fmt: off
FIXTURES = {
    4: (
        [
            5, 1, 4, 1, 4, 8, 0, 10, 0, 10,
            6, 9, 0, 3, 2, 2, 0, 6, 0, 3,
            7, 1, 3, 11, 2, 7, 5, 11, 12, 11,
        ],
        1,
        [
            [1, 22, 23, 0, -1, -1], [0, 30, 25, 3, -1, -1],
            [1, 26, 21, 0, -1, -1], [0, 32, 27, 1, -1, -1],
            [1, 21, 27, 1, -1, -1], [0, 37, 32, 0, -1, -1],
            [1, 27, 25, 0, -1, -1],
        ],
        [[32, 36], [35, 25]],
        False,
    ),
    82: (
        [
            1, 6, 8, 9, 1, 10, 0, 2, 0, 10,
            2, 4, 0, 3, 7, 5, 0, 7, 0, 3,
            4, 2, 1, 11, 5, 3, 6, 11, 12, 11,
        ],
        0,
        [
            [0, 32, 27, 2, -1, -1], [1, 27, 32, 0, -1, -1],
            [0, 35, 36, 0, -1, -1], [1, 32, 33, 3, 58, 3],
        ],
        [[36, 32], [47, 42]],
        False,
    ),
    78: (
        [
            8, 1, 7, 1, 9, 10, 0, 4, 0, 10,
            3, 2, 0, 5, 5, 7, 0, 6, 0, 2,
            6, 11, 3, 1, 2, 11, 12, 11, 4, 3,
        ],
        0,
        [
            [0, 30, 25, 1, -1, -1], [1, 20, 25, 3, -1, -1],
            [0, 34, 29, 3, 56, 1], [1, 27, 32, 3, -1, -1],
            [0, 35, 20, 0, -1, -1], [1, 19, 23, 0, -1, -1],
        ],
        [[20, 21], [45, 46]],
        True,
    ),
}

# Test game 82, just before ply 40. No opposing setup or later moves.
HALF = [
    3, 2, 9, 1, 3, 10, 0, 6, 0, 4,
    2, 7, 0, 10, 7, 5, 0, 8, 0, 5,
    1, 11, 4, 2, 1, 11, 12, 11, 6, 3,
]
PREFIX = [
    [1, 22, 21, 0, -1, -1], [0, 43, 38, 0, -1, -1], [1, 24, 23, 0, -1, -1],
    [0, 41, 36, 0, -1, -1], [1, 27, 32, 2, -1, -1], [0, 47, 46, 0, -1, -1],
    [1, 21, 27, 0, -1, -1], [0, 32, 27, 3, 56, -1], [1, 23, 27, 0, -1, -1],
    [0, 34, 29, 1, -1, -1], [1, 19, 23, 0, -1, -1], [0, 29, 28, 1, -1, -1],
    [1, 27, 28, 3, -1, -1], [0, 39, 14, 1, -1, -1], [1, 9, 14, 1, -1, -1],
    [0, 44, 34, 0, -1, -1], [1, 14, 34, 3, -1, -1], [0, 49, 9, 0, -1, -1],
    [1, 4, 9, 2, -1, -1], [0, 9, 4, 0, -1, -1], [1, 10, 11, 0, -1, -1],
    [0, 54, 8, 2, -1, -1], [1, 11, 17, 0, -1, -1], [0, 4, 3, 2, -1, -1],
    [1, 17, 22, 0, -1, -1], [0, 33, 26, 3, -1, -1], [1, 22, 27, 0, -1, -1],
    [0, 38, 32, 0, -1, -1], [1, 27, 26, 0, -1, -1], [0, 30, 25, 1, -1, -1],
    [1, 26, 25, 1, -1, -1], [0, 35, 25, 3, -1, 1], [1, 12, 11, 0, -1, -1],
    [0, 32, 27, 0, -1, -1], [1, 15, 21, 0, -1, -1], [0, 36, 30, 0, -1, -1],
    [1, 11, 15, 0, -1, -1], [0, 27, 26, 0, -1, -1], [1, 21, 26, 3, -1, -1],
]
# fmt: on


def data():
    rng = np.random.default_rng(12801)
    x = rng.normal(size=(9, model.HIDDEN))
    draws = rng.integers(-2, 3, size=(9, 4, 2)) / 2
    w = rng.dirichlet(np.ones(4), size=9)
    return x, draws, w


def test_shared_weights_and_jackknife_unit():
    x, draws, w = data()
    a = fit.fit_means(x, draws, w)
    assert a["first"] == model.coefficients(x, draws[:, 0])
    assert a["mean"]["count"] == a["behavior"]["count"] == len(x)
    for label, weight in (("mean", np.full_like(w, 0.25)), ("behavior", w)):
        response = (draws * weight[..., None]).sum(1)
        c, s, b = model.estimate(x, response)
        for j, key in enumerate(model.MODES):
            np.testing.assert_allclose(a[label][key]["weights"], b[:, j])
            pred = []
            for k in range(len(x)):
                mask = np.arange(len(x)) != k
                p, q, h = model.estimate(x[mask], response[mask])
                pred.append(model.design(x, p, q) @ h[:, j])
            design = model.design(x, c, s)
            cov = np.array(a[label][key]["covariance"])
            np.testing.assert_allclose(
                (design @ cov @ design.T).diagonal(),
                (len(x) - 1) * np.var(pred, axis=0),
            )


def test_gains_permutation_separation_and_out_of_sample():
    x, g, w = data()
    a = fit.fit_means(x, g, w)
    b = fit.fit_means(x, g[:, ::-1], w[:, ::-1])
    assert a["mean"] == b["mean"]
    for key in model.MODES:
        np.testing.assert_allclose(
            a["behavior"][key]["weights"], b["behavior"][key]["weights"]
        )
    y = g.mean(1)
    pred = fit.leave_one_out(x, y)
    g[0, :, 1] = 1
    assert fit.fit_means(x, g, w)["mean"]["fast"] == a["mean"]["fast"]
    np.testing.assert_allclose(fit.leave_one_out(x, g.mean(1))[0], pred[0])


def test_invalid_weights_and_scores():
    x, g, w = data()
    for bad in (w[:, 1:], -w, 2 * w, w * np.nan, np.stack([w, w])):
        with pytest.raises(ValueError):
            fit.fit_means(x, g, bad)
    for bad in (g[:, 1:], g + 0.001, g[:, 0], g * np.nan):
        with pytest.raises(ValueError):
            fit.fit_means(x, bad, w)
    with pytest.raises(ValueError):
        model.coefficients(x, g.mean(1))


def test_jobs_discard_opposing_army_and_results(tmp_path):
    half, first, h, moves, staged = FIXTURES[4]
    r = {
        "n": 5,
        "board": [-1] * 30 + half,
        "first": first,
        "prefix": h,
        "case": {"t": len(h), "moves": moves, "staged": staged},
        "searched": "unused",
    }
    f = tmp_path / "in"
    f.write_text(json.dumps(r))
    (a,) = games.positions(f)
    r.update(board=[-8] * 30 + half, searched=None, fast="unused")
    f.write_text(json.dumps(r))
    (b,) = games.positions(f)
    assert a == b == (5, half, first, h, r["case"])


def test_validation_rejects_missing_draws_and_inconsistent_scenarios():
    with pytest.raises(ValueError, match="missing draws"):
        fit.gains(
            None,
            {"case": {}, "first": 0, "prefix": [], "n": 3},
            {"n": 3, "records": []},
            set(),
        )
    with pytest.raises(ValueError, match="incomplete"):
        evaluation.schedule([], 128)


def test_choosing_requires_no_return_or_record():
    seen = []
    heads = {"128": SimpleNamespace(prefer=lambda v: seen.append(v) or True)}
    assert evaluation.select(heads, None) == {"124": False, "128": False}
    assert evaluation.select(heads, [1, 2]) == {"124": False, "128": True}
    assert seen == [[1, 2]]


def test_rank_loss_only_scores_live_origins():
    p = np.zeros((2, 1, 12))
    p[0, 0, 7] = 1.0
    p[1, 0, 1] = 1.0
    board = [-1] * 30
    board[2] = -8
    assert belief.losses([2], p, board).tolist() == [[0], [2]]


def test_rejects_visible_enemy_rank_before_sampling():
    half, first, h, *_ = FIXTURES[4]
    v = reconstruct([0] * 30 + half, 0, first, h)
    b = list(v.board)
    b[b.index(-13)] = -6
    bad = replace(v, board=tuple(b))
    with pytest.raises(ValueError, match="unmasked"):
        games.sample(None, bad)
    with pytest.raises(ValueError, match="unmasked"):
        belief.behavior(None, bad, [])


@LOCAL
@pytest.mark.parametrize("n", [4, 82, 78])
@torch.no_grad()
def test_same_worlds_from_both_seats_and_staging(n):
    games.search.setup()
    base = games.search.reserve.player
    half, first, h, moves, stage = FIXTURES[n]
    own = [0] * 30 + half
    v = reconstruct(own, 0, first, h)
    rotated = reconstruct(own[::-1], 1, first ^ 1, list(map(reverse, h)))
    assert v == rotated
    proposal = games.search.proposal(base.actor, v, tuple(moves[0]))
    d = json.loads(json.dumps(dict(proposal, staged=stage)))
    assert d["moves"] == moves
    assert games.resume(base, own, first, h, d, 0) == games.resume(
        base, own, first, h, d, 1
    )
    with pytest.raises(ValueError):
        games.resume(base, own, first, h, dict(d, staged=not stage), 0)
    boards = games.sample(base, v)
    assert boards == games.sample(base, rotated)
    for b in boards:
        assert Simulation(b, v.history).decision() == v
    weights = belief.behavior(base.actor, v, boards)
    assert weights.sum() == pytest.approx(1.0)
    changed = [[min(r, 0) for r in b] for b in boards]
    np.testing.assert_array_equal(weights, belief.behavior(base.actor, v, changed))
    np.testing.assert_allclose(
        weights[::-1], belief.behavior(base.actor, v, boards[::-1]), rtol=1e-5
    )
    with pytest.raises(ValueError, match="unmatched"):
        fit.gains(
            base,
            {"case": d, "board": boards[0], "first": first, "prefix": h, "n": n},
            {"n": n, "records": [{"board": boards[-1]}] * 4},
            set(),
        )


def test_rescoring_is_identical_to_refitting_single_draw_models():
    x, gains, _ = data()
    z = x[[0, 2, 5]]
    rng = np.random.default_rng(12803)
    index = rng.integers(4, size=(len(x), study.REPEATS))
    q = study.rescore(x, gains[:, :, 1], z)
    for k in (0, 1, 30, study.REPEATS - 1):
        sample = gains[np.arange(len(x)), index[:, k], 1]
        c, s, w = model.estimate(x, sample)
        np.testing.assert_allclose(q[:, k], model.design(z, c, s) @ w)
    np.testing.assert_allclose(study.rescore(x, -gains[:, :, 1], z), -q)
    with pytest.raises(ValueError):
        study.rescore(x, gains, z)


def test_study_has_only_two_routes_and_no_enemy_setup():
    d = {
        "old": 1,
        "chosen": 0,
        "draws": "1001",
        "own": FIXTURES[4][0],
        "at": 0,
        "games": [{"moves": [], "score": 1}, {"moves": [], "score": 0}],
    }
    html = study.page([((False, 1), (1, 0, "move", "start", "change"), d)])
    assert json.loads(html.split("const games = ")[1].split(";", 1)[0]) == [d]
    for key in ("original", "camp", "candidate", "mean", "prior"):
        assert html.count(f'id="{key}"') == 1
    assert "version = 2" not in html
    with pytest.raises(ValueError):
        study.page([])


def test_inverse_control_screen_never_sees_what_happens_next(monkeypatch):
    half, _, h, *_ = FIXTURES[82]
    own = [0] * 30 + half
    v = reconstruct(own, 0, 0, [])
    recorded = tuple(h[0][1:3])
    before = next(a for a in v.actions if a != recorded)
    monkeypatch.setattr(control, "speculative", lambda u, m: m == before)

    def prior(actor, u):
        assert u == v
        return [int(a == before) for a in v.actions]

    monkeypatch.setattr(control, "neural_prior", prior)
    base = SimpleNamespace(actor=None, propose=lambda u, m, until: (recorded, 3))
    assert control.candidates(base, own, 0, h[:1]) == {0: before}
    assert control.candidates(base, own, 0, h[:2]) == {0: before}
    base.propose = lambda *args: (None, None)
    assert control.candidates(base, own, 0, h[:2]) == {}


def test_control_pairing_and_score_guard():
    old = {"n": 1, "name": "web", "first": 0, "score": 0.5, "checked": False}
    row = {**old, "events": [], "board": [0] * 30 + FIXTURES[82][0]}
    assert control.validate(row, old, None) == 0.5
    for changed in (dict(old, first=1), dict(old, score=1), dict(old, checked=True)):
        with pytest.raises(ValueError):
            control.validate(row, changed, None)


@LOCAL
@torch.no_grad()
def test_delayed_return_with_only_public_history(monkeypatch):
    search = games.search
    search.setup()
    state = search.State(search.reserve.Pending(), used=True)
    head = evaluation.readers()["128"]
    for seat in (0, 1):
        own = [0] * 30 + HALF
        h = PREFIX
        if seat:
            h, own = list(map(reverse, h)), own[::-1]
        args = own, seat, 1 ^ seat, h, state
        v = reconstruct(*args[:4])
        assert order.candidate(v, (30, 36))
        assert not order.candidate(v, (30, 25))
        prev = list(h)
        trial = order.Trial(search.reserve.player, head)
        m, post = trial.step(*args)
        assert trial.trace == (40, (30, 36), (30, 25), True)
        assert order.rotate(m, seat) == (30, 25) and post == state and h == prev
    monkeypatch.setattr(order, "safe_replacement", lambda *a: None)
    trial = order.Trial(search.reserve.player, head)
    assert order.rotate(trial.step(*args)[0], seat) == (30, 36)
    assert not trial.trace[-1]


def test_order_requires_a_direct_road_even_for_engineers():
    for x, y in [(26, 31), (28, 33), (25, 31), (6, 10), (25, 27)]:
        empty = [0] * 60
        empty[x] = 1
        assert (x, y) in order.moves(empty, 0)
        assert not order.direct(x, y)
        assert not order.direct(59 - x, 59 - y)
    for x, y in [(25, 30), (27, 32), (32, 31), (11, 15), (48, 52)]:
        assert order.direct(x, y) and order.direct(59 - x, 59 - y)
