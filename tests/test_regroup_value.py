"""Regression and privacy checks for paired continuation transfer."""

import json
from copy import deepcopy

import numpy as np
import pytest
import torch

from junqi.challenge119 import reverse
from junqi.envs.game import private_setup, reconstruct, rotate
from junqi.models import regroup_value as model
from junqi.models.choice_belief import distribution
from junqi.models.regroup import WIDTH
from junqi.search.evidence import Evidence
from junqi.search.matched import complete
from junqi.search.sampling import Sampler
from junqi.search.tree import Simulation
from scripts import continuation_eval as ev
from scripts import continuation_games as games
from scripts import fit_continuation as fit
from scripts import regroup_search as search
from scripts import reserve_arena as arena
from scripts.assault_games import BASE, BELIEF, blocks


def data():
    rng = np.random.default_rng(12606)
    x = rng.normal(size=(16, model.HIDDEN))
    y = rng.integers(-2, 3, size=(16, 2)) / 2
    x[:, 3] = 0
    x[2, 3] = 1
    return x, y


def test_jackknife_restandardizes_each_subsample_and_separates_labels():
    x, y = data()
    state = model.coefficients(x, y)
    swapped = model.coefficients(x, y[:, ::-1])
    assert state["fast"] == swapped["searched"] and state["searched"] == swapped["fast"]
    changed = model.coefficients(x, np.column_stack([y[:, 0], -y[:, 1]]))
    assert state["fast"] == changed["fast"]
    assert state["searched"] != changed["searched"]
    held = x[[1, 5, 9]]
    a = model.design(held, state["center"], state["scale"])
    predictions = []
    for i in range(len(x)):
        mask = np.arange(len(x)) != i
        c, s, b = model.estimate(x[mask], y[mask])
        predictions.append(model.design(held, c, s) @ b)
    var = (len(x) - 1) * np.var(predictions, axis=0)
    for j, mode in enumerate(model.MODES):
        cov = np.array(state[mode]["covariance"])
        np.testing.assert_allclose((a @ cov @ a.T).diagonal(), var[:, j], rtol=1e-6)


def test_pair_order_frozen_encoder_and_uncertainty():
    x, y = data()
    state = model.coefficients(x, y)
    seed = torch.get_rng_state()
    net = model.Value(state)
    assert torch.equal(seed, torch.get_rng_state())
    pair = np.zeros((2, WIDTH))
    pair[0, model.BOMB] = 1
    score, se = net.score(pair.tolist())
    assert net.score(pair[::-1].tolist()) == pytest.approx((-score, se))
    state["searched"]["weights"] = [0.01] + [0.0] * model.HIDDEN
    state["searched"]["covariance"] = np.eye(model.HIDDEN + 1).tolist()
    p = pair.tolist()
    assert model.Value(state).prefer(p)
    assert not model.Value(state, guarded=True).prefer(p)
    state["scale"][1] = 0
    with pytest.raises(ValueError, match="scale"):
        model.Value(state)


def test_invalid_pairs_and_rewards_rejected():
    with pytest.raises(ValueError, match="bomb"):
        model.differences(model.encoder(), np.zeros((2, 2, WIDTH)))
    with pytest.raises(ValueError, match="pairs"):
        model.differences(model.encoder(), np.full((2, 2, WIDTH), np.nan))
    x, y = data()
    y[2, 1] = 0.25
    with pytest.raises(ValueError, match="returns"):
        model.coefficients(x, y)
    with pytest.raises(ValueError, match="returns"):
        model.coefficients(x[:2], y[:2])


def test_selection_ignores_outcomes_and_excludes_mirrors(tmp_path):
    rows = []
    for n, family, b in next(blocks("train", 32, 12501)):
        rows.append(
            {
                "n": n,
                "families": family,
                "board": b,
                "cases": [{"first": n // 16, "scores": [1, 0]}],
            }
        )
    path = tmp_path / "source"

    def write():
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))

    write()
    expected = list(games.schedule(path, 1))
    assert len(expected) == 32 and len({a[0] for a in expected}) == 32
    for r in rows:
        r["cases"][0]["scores"] = [0, 1]
    write()
    assert expected == list(games.schedule(path, 1))
    rows[1]["board"][30:] = [
        x for i in range(30, 60, 5) for x in rows[0]["board"][i : i + 5][::-1]
    ]
    write()
    with pytest.raises(ValueError, match="partition"):
        list(games.schedule(path, 1))


def test_test_set_spans_both_initiatives_and_distinct_opponents():
    jobs = list(ev.fresh.schedule(ev.POOLS, ev.SEED, 4))
    rows = [
        {"n": n, "name": name, "board": b, "first": first} for n, name, b, first in jobs
    ]
    assert len(ev.validate(rows, jobs)) == 12
    with pytest.raises(ValueError):
        ev.validate(rows[:-1], jobs)
    with pytest.raises(ValueError, match="groups"):
        ev.validate(rows[:-1], jobs[:-1])
    rows[1]["first"] = 0
    with pytest.raises(ValueError, match="schedule"):
        ev.validate(rows, jobs)


def test_scoring_retains_games_without_offer_and_groups_by_rival():
    baseline = np.full(12, 0.5)
    rows = [{"score": v, "after": float(v)} for v in baseline]
    rows[2]["after"] = 1.0
    rows[3]["after"] = 1.0
    decisions = [ev.picks(None, False, None, None) for _ in rows]
    decisions[2]["searched"] = True
    decisions[3]["searched"] = True
    scores = ev.score(rows, decisions)
    s = ev.summary(scores["searched"], scores["fast"])
    assert (s["gain"], s["better"], s["worse"]) == (1, 2, 0)
    assert s["omit"] == [0, 12.5]
    assert s["interval"] == [0, 25]


# 125, independent game 14. Only our initial ranks and public events.
OWN = [0] * 30 + [
    5,
    1,
    2,
    2,
    4,
    3,
    0,
    10,
    0,
    8,
    1,
    6,
    0,
    5,
    6,
    4,
    0,
    1,
    0,
    7,
    2,
    3,
    10,
    11,
    9,
    3,
    7,
    11,
    12,
    11,
]
PREFIX = [
    [1, 27, 23, 0, -1, -1],
    [0, 30, 25, 1, -1, -1],
    [1, 26, 25, 1, -1, -1],
    [0, 37, 36, 0, -1, -1],
    [1, 25, 35, 1, -1, -1],
]
MOVES = [[36, 30], [54, 48]]
LOCAL = pytest.mark.skipif(
    not BASE.exists() or not BELIEF.exists(), reason="local weights"
)


@LOCAL
def test_variations_survive_hidden_resampling_and_rotation(monkeypatch):
    arena.setup()
    actor = arena.player.actor
    v = reconstruct(OWN, 0, 1, PREFIX)
    swap = reconstruct(OWN[::-1], 1, 0, [reverse(e) for e in PREFIX])
    assert swap == v
    d = search.proposal(actor, v, tuple(MOVES[0]))
    assert d == search.proposal(actor, swap, tuple(MOVES[0]))
    assert d["moves"] == list(map(tuple, MOVES))
    case = json.loads(json.dumps(d))
    boards = complete(
        v,
        Sampler(
            Evidence(v.history, stable_sampling=True), [[1.0] * 12 for _ in range(25)]
        ),
        distribution(arena.player.belief, v.history).tolist(),
        seed=12613,
        count=16,
    )
    assert len(set(map(tuple, boards))) == 16
    heads = ev.readers(json.loads(model.MODEL.read_text()))
    for b in boards:
        assert private_setup(b, 0) == OWN
        u = Simulation(b, v.history).decision()
        assert v == u
        pair = fit.public_case(actor, b, 1, PREFIX, case)
        for head in heads.values():
            assert head.score(pair) == head.score(d["x"])
    bad = deepcopy(case)
    bad["x"][0][0] = 2
    with pytest.raises(ValueError, match="masked"):
        fit.public_case(actor, boards[0], 1, PREFIX, bad)
    monkeypatch.setattr(games.transfer, "actor", actor, raising=False)
    args = boards[0], 1, PREFIX, MOVES
    runs = games.branches(*args)
    assert runs == games.branches(*args, seat=1)
    assert fit.reward(*args, runs) == runs[1][1] - runs[0][1]
    with pytest.raises(ValueError, match="fork"):
        fit.reward(*args, runs[::-1])
    with pytest.raises(ValueError, match="return"):
        fit.reward(*args, [(runs[0][0], -1), runs[1]])


@LOCAL
def test_live_search_restores_prefix_in_both_seats():
    search.setup()
    heads = ev.readers(json.loads(model.MODEL.read_text()))
    for head in heads.values():
        for seat in (0, 1):
            own = OWN[::-1] if seat else OWN
            line = [reverse(e) for e in PREFIX] if seat else PREFIX
            player = search.Trial(search.reserve.player, head, mode="learned")
            state = None
            for t in (1, 3, 5):
                m, state = player.step(own, seat, 1 ^ seat, line[:t], state)
                if t < 5:
                    assert m == tuple(line[t][1:3])
            (offer,) = player.trace
            assert head.prefer(offer["x"])
            assert state.used and rotate(m, seat) == tuple(MOVES[1])


def test_fork_keeps_post_decision_state_on_both_branches():
    class Base:
        def step(self, own, side, first, events, pending):
            assert pending == "kept"
            return (23, 24), "done"

    for seat in (0, 1):
        for m in MOVES:
            fork = games.Continue(None, 5, tuple(m), Base(), "kept")
            assert fork.step([], seat, 1 ^ seat, PREFIX) == (rotate(m, seat), "kept")
            assert fork.step([], seat, 1 ^ seat, PREFIX + [None, None], "kept") == (
                (23, 24),
                "done",
            )


def test_first_prefix_difference_is_not_the_branch_decision():
    from scripts.continuation_shift import difference

    assert difference(PREFIX, PREFIX) == ("same", 5)
    assert difference(PREFIX, PREFIX[:3]) == ("one stopped", 3)
    b = deepcopy(PREFIX)
    b[1][2] = 8
    assert difference(PREFIX, b) == ("us", 1)
    b[0][2] = 27
    assert difference(PREFIX, b) == ("opponent", 0)
    b = deepcopy(PREFIX)
    b[0][3] = 1
    with pytest.raises(ValueError, match="incompatible"):
        difference(PREFIX, b)


def test_replay_template_has_four_versions_and_only_explicit_frames():
    from scripts.continuation_study import page

    pack = {"at": 2, "own": OWN[30:], "games": [{"moves": PREFIX, "score": 0}] * 4}
    html = page([((0, 0, 1), (1, 0, "试走", "局面", "结果"), pack)])
    assert json.loads(html.split("const games = ")[1].split(";", 1)[0]) == [pack]
    assert html.count('id="other"') == 1 and "version = 3" in html
    with pytest.raises(ValueError):
        page([])
