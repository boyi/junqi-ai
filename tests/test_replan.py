"""Public prefix fixtures, temporal credit, and rotated two-stage play."""

import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from junqi.challenge119 import reverse
from junqi.envs.game import reconstruct, rotate
from junqi.models import regroup, replan
from junqi.models import replan_value as model
from junqi.models.choice_belief import distribution
from junqi.search.evidence import Evidence
from junqi.search.matched import complete
from junqi.search.sampling import Sampler
from junqi.search.tree import Simulation
from scripts import fit_replan as fit
from scripts import replan_eval as evaluation
from scripts import replan_games as games
from scripts import replan_search as search
from scripts.assault_games import BASE, BELIEF, blocks

LOCAL = pytest.mark.skipif(
    not BASE.exists() or not BELIEF.exists(), reason="local assets"
)
# Only our own half, initiative, public events through the reply, and the two moves.
# fmt: off
FIXTURES = {
    19: [
        [
            2, 3, 7, 4, 5, 4, 0, 10, 0, 8,
            6, 7, 0, 6, 1, 1, 0, 3, 0, 1,
            10, 9, 2, 11, 11, 3, 2, 5, 12, 11,
        ],
        0,
        [
            [0, 32, 27, 1, -1, -1], [1, 22, 27, 3, -1, -1],
            [0, 34, 29, 1, -1, -1], [1, 24, 29, 3, -1, -1],
            [0, 39, 19, 1, -1, -1], [1, 10, 11, 0, -1, -1],
            [0, 19, 14, 1, -1, -1], [1, 11, 17, 0, -1, -1],
            [0, 14, 9, 1, -1, -1], [1, 17, 23, 0, -1, -1],
            [0, 9, 13, 0, -1, -1], [1, 23, 29, 0, -1, -1],
            [0, 37, 38, 0, -1, -1], [1, 25, 30, 1, -1, -1],
            [0, 13, 7, 1, -1, -1], [1, 12, 11, 0, -1, -1],
            [0, 38, 34, 0, -1, -1], [1, 29, 23, 0, -1, -1],
            [0, 7, 13, 0, -1, -1], [1, 30, 31, 1, -1, -1],
        ],
        [[34, 19], [7, 13]],
    ],
    42: [
        [
            2, 1, 2, 1, 4, 6, 0, 10, 0, 10,
            8, 5, 0, 7, 5, 4, 0, 3, 0, 7,
            3, 11, 3, 6, 1, 11, 12, 11, 2, 9,
        ],
        1,
        [
            [1, 27, 32, 1, -1, -1], [0, 37, 32, 3, -1, 1],
            [1, 24, 23, 0, -1, -1], [0, 43, 38, 0, -1, -1],
            [1, 23, 27, 0, -1, -1], [0, 34, 29, 1, -1, -1],
            [1, 27, 32, 0, -1, -1], [0, 38, 34, 0, -1, -1],
            [1, 32, 38, 0, -1, -1], [0, 29, 28, 2, -1, -1],
            [1, 38, 34, 3, -1, -1], [0, 39, 24, 0, -1, -1],
            [1, 20, 21, 0, -1, -1], [0, 44, 29, 0, -1, -1],
            [1, 21, 27, 0, -1, -1],
        ],
        [[24, 23], [44, 29]],
    ],
    50: [
        [
            3, 1, 7, 6, 3, 10, 0, 6, 0, 4,
            5, 2, 0, 2, 9, 1, 0, 2, 0, 1,
            8, 11, 3, 10, 7, 11, 12, 11, 4, 5,
        ],
        1,
        [
            [1, 27, 32, 3, -1, -1], [0, 35, 36, 0, -1, -1],
            [1, 22, 27, 0, -1, -1], [0, 44, 38, 0, -1, -1],
            [1, 27, 23, 0, -1, -1],
        ],
        [[36, 32], [44, 38]],
    ],
    70: [
        [
            3, 3, 2, 1, 4, 10, 0, 6, 0, 5,
            10, 3, 0, 9, 8, 2, 0, 1, 0, 7,
            7, 1, 4, 11, 6, 2, 5, 11, 12, 11,
        ],
        1,
        [
            [1, 27, 32, 1, -1, -1], [0, 40, 36, 0, -1, -1],
            [1, 32, 33, 1, -1, -1], [0, 43, 38, 0, -1, -1],
            [1, 33, 31, 1, -1, -1],
        ],
        [[36, 32], [43, 38]],
    ],
    95: [
        [
            6, 1, 7, 1, 4, 3, 0, 10, 0, 10,
            6, 4, 0, 1, 2, 3, 0, 5, 0, 9,
            3, 5, 8, 11, 2, 2, 7, 11, 12, 11,
        ],
        0,
        [
            [0, 32, 27, 1, -1, -1], [1, 19, 23, 0, -1, -1],
            [0, 27, 26, 1, -1, -1], [1, 25, 26, 1, -1, -1],
            [0, 37, 36, 0, -1, -1], [1, 23, 27, 0, -1, -1],
            [0, 30, 20, 1, -1, -1], [1, 27, 32, 0, -1, -1],
        ],
        [[36, 32], [30, 20]],
    ],
}
# fmt: on


def setup_case(i):
    half, first, events, moves = FIXTURES[i]
    plan = replan.Intention(len(events) - 2, *map(tuple, moves))
    return reconstruct([0] * 30 + half, 0, first, events), plan


def test_intention_has_exactly_one_chance_and_only_own_previous_move():
    v, p = setup_case(42)
    assert p.matches(v, p.bomb)
    assert not replace(p, at=p.at + 2).matches(v, p.bomb)
    assert not replace(p, at=p.at - 2).matches(v, p.bomb)
    assert not replace(p, instead=(1, 2)).matches(v, p.bomb)
    assert not p.matches(v, (p.bomb[0], p.bomb[1] - 1))
    board = list(v.board)
    board[0] = -8
    with pytest.raises(ValueError, match="unmasked"):
        replan.options(None, replace(v, board=tuple(board)), p.bomb, p)


def test_evidence_follows_the_piece_that_just_moved():
    features = []
    for i in (50, 70):
        half, first, h, moves = FIXTURES[i]
        v = reconstruct([0] * 30 + half, 0, first, h[:-2])
        old, new = map(tuple, moves)
        guard = regroup.Guard(v, Evidence(v.history))
        prior = [1 / len(v.actions)] * len(v.actions)
        rows = replan.features(v, prior, old, v.actions.index(new), guard, second=False)
        assert all(len(x) == replan.WIDTH for x in rows)
        features.append(rows[0][regroup.WIDTH :])
    assert features[0][1:5] == [1 / 6, 0, False, False]
    assert features[1][1:5] == [2 / 6, 2 / 4, True, True]


def test_active_plan_survives_and_unused_intention_expires():
    _v, p = setup_case(42)
    base = SimpleNamespace(actor=None)

    def step(*_):
        return p.bomb, SimpleNamespace(inner="forced")

    base.step = step
    trial = search.Trial(base, True, True)
    moved, state = trial.step([], 0, 1, [], search.State(None, True, p))
    assert moved == p.bomb and state.inner.inner == "forced" and state.used
    assert state.plan is None and not trial.trace
    with pytest.raises(TypeError):
        trial.step([], 0, 1, [], {})


def test_no_oracle_and_no_crossfold_opening_leaks(monkeypatch):
    d = torch.arange(8) % 4
    pairs = torch.zeros(8, 2, replan.WIDTH)
    pairs[:, 0, 0] = d
    s = torch.tensor([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]] * 4)
    data = fit.Data(pairs, pairs, torch.ones(8, dtype=torch.bool), s, d)
    seen = []

    def fake(x, y, seed):
        fold = seed - 12720
        assert x.shape[0] == 6 and (x[:, 0, 0] != fold).all()
        seen.append(fold)
        return lambda test: torch.ones(len(test))

    monkeypatch.setattr(fit, "fit", fake)
    monkeypatch.setattr(model, "restore", lambda predictor: predictor)
    target, changes = fit.targets(data)
    assert seen == list(range(4)) and changes == 8
    assert target.equal(s[:, 2] - s[:, 0]) and target.sum() == 4


def test_reader_rejects_crossed_scores_and_inconsistent_openings(tmp_path):
    source = tmp_path / "train"
    board = next(blocks("train", 32, 12501))[0][2]
    x = [[0.0] * replan.WIDTH] * 2
    r = {
        "n": 0,
        "board": board,
        "first": 0,
        "scores": [1, 0, 0],
        "root": {"t": 2, "moves": [[1, 2], [2, 3]], "x": x},
        "reply": None,
    }

    def read():
        source.write_text(json.dumps(r))
        return fit.read(source, "train", set())

    assert not read().available[0]
    r["scores"] = [1, 0, 1]
    with pytest.raises(ValueError, match="order"):
        read()
    r["reply"] = {"t": 6, "moves": [[1, 2], [2, 3]], "x": x}
    with pytest.raises(ValueError, match="order"):
        read()
    r["reply"]["t"] = 4
    assert read().available[0]
    with pytest.raises(ValueError, match="partition"):
        fit.read(source, "dev", set())


def test_routing_has_no_access_to_outcomes_or_unused_future():
    stop = SimpleNamespace(prefer=lambda x: False)
    trap = SimpleNamespace(
        prefer=lambda x: pytest.fail("read an unplayed continuation")
    )
    r = {"x": []}
    assert evaluation.pick(r, r, (stop, trap)) == 0
    assert evaluation.pick(r, None, (True, trap)) == 1
    assert evaluation.pick(r, r, (True, False)) == 1
    assert evaluation.pick(r, r, (True, True)) == 2
    assert evaluation.pick(None, None, (trap, trap)) == 0


def test_grouped_resampling_and_temporal_order():
    a = np.array([1.0] * 4 + [0.0] * 8)
    out = evaluation.summary(a, np.zeros(12), 4)
    assert out["ci"] == [0.0, 100.0] and out["gains"] == 4
    with pytest.raises(ValueError):
        evaluation.summary(a[:4], a[:4], 4)
    with pytest.raises(ValueError, match="initiative"):
        games.arena.play([], 0, initiative=2)


def test_heads_are_antisymmetric_and_reloadable():
    state = torch.get_rng_state()
    for net in model.load():
        assert torch.equal(state, torch.get_rng_state())
        a, b = [[i / 10] * replan.WIDTH for i in (1, 2)]
        assert net.gain([a, b]) == pytest.approx(-net.gain([b, a]), abs=1e-6)
        assert not net.prefer([a, a])
        with pytest.raises(ValueError, match="invalid"):
            net.gain([[float("nan")] * replan.WIDTH, b])


@LOCAL
@pytest.mark.parametrize("i", [19, 42, 50, 70, 95])
def test_masked_reply_and_hidden_reassignment(i):
    games.arena.setup()
    actor = games.arena.player.actor
    v, p = setup_case(i)
    half, first, events, _ = FIXTURES[i]
    swap = reconstruct(
        half[::-1] + [0] * 30, 1, first ^ 1, [reverse(e) for e in events]
    )
    assert v == swap
    actual = (36, 31) if i == 70 else p.bomb
    d = search.proposal(actor, v, actual, p)
    assert d == search.proposal(actor, swap, actual, p)
    fallback = search.proposal(actor, v, actual, p, True)
    if i == 19:
        assert d is None and fallback["moves"][1] == (13, 14)
        assert model.load()[1].prefer(fallback["x"])
    if i == 70:
        assert d is None
    if i == 42:
        assert d["moves"] == [(24, 23), (49, 34)]
    boards = complete(
        v,
        Sampler(
            Evidence(v.history, stable_sampling=True), [[1.0] * 12 for _ in range(25)]
        ),
        distribution(games.arena.player.belief, v.history).tolist(),
        seed=12742,
        count=12,
    )
    assert len(set(map(tuple, boards))) == 12
    for b in boards:
        u = Simulation(b, v.history).decision()
        assert v == u and search.proposal(actor, u, actual, p) == d
        assert search.proposal(actor, u, actual, p, True) == fallback


@LOCAL
def test_live_second_choice_replays_both_seats():
    search.search.setup()
    half, first, events, moves = FIXTURES[42]
    for seat in (0, 1):
        own = half[::-1] + [0] * 30 if seat else [0] * 30 + half
        line = [reverse(e) for e in events] if seat else events
        for adopt in (True, False):
            player = search.Trial(search.search.reserve.player, True, adopt)
            state = None
            for t in range(first, len(line) + 1, 2):
                m, state = player.step(own, seat, first ^ seat, line[:t], state)
                if t < len(line):
                    assert m == tuple(line[t][1:3])
            assert rotate(m, seat) == ((49, 34) if adopt else tuple(moves[0]))
            assert len(player.trace) == 2 and state.used and state.plan is None


@LOCAL
def test_fast_triples_are_rotation_equivariant():
    games.arena.setup()
    g = next(blocks("dev", 32, 12502))[:12]
    a, b = games.play(g, 0), games.play(g, 1)
    assert any(row[1] for row in a)
    for (x, d, e), (y, f, h) in zip(a, b, strict=True):
        assert (d, e) == (f, h)
        for u, v in zip(x, y, strict=True):
            games.arena.verify(u, v)
