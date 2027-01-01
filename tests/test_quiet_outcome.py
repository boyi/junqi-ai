"""Frozen afterstate tests. No volunteer data, true enemy deployment or suffix."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from junqi import challenge119, challenge140
from junqi.envs.game import Memory, reconstruct
from junqi.models import quiet_outcome as value
from junqi.search import outlast
from junqi.search import quiet_value as search
from scripts import outcome_games as games
from scripts import outcome_probe as probe
from scripts import outcome_report as report
from scripts import outcome_search as runner
from scripts import outcome_seeds as seeds
from scripts import outcome_train as train

ROOT = Path(__file__).parents[1]


def fixture():
    r = json.loads((ROOT / "tests/paired150.json").read_text())["158"]
    return [0] * 30 + r["own"], r["first"], r["events"]


def test_uninterrupted_draw_needs_exactly_remaining_quiet_plies():
    assert train.target(0.5, 65, 5) == 1
    assert train.target(0.5, 0, 70) == 1
    assert train.target(0.5, 65, 75) == 2
    assert train.target(0, 69, 1) == 0  # Blocked before quiet-clock adjudication.
    assert train.target(1, 69, 1) == 3
    with pytest.raises(ValueError, match="impossible"):
        train.target(0.5, 60, 9)


def test_direct_value_is_exactly_the_view_after_our_public_move():
    own, f, h = fixture()
    v = reconstruct(own, 0, f, h)
    x = value.direct(v, (50, 15))
    m = Memory(own, 0, f)
    for e in h + [[0, 50, 15, 0, -1, -1]]:
        m.push(e)
    assert value.vector(m.board, tuple(m.history), m.quiet) == x
    assert len(x) == value.WIDTH
    assert x != value.direct(v, (50, 46))
    with pytest.raises(ValueError, match="clock"):
        value.vector(m.board, tuple(m.history), m.quiet + 1)
    with pytest.raises(ValueError, match="quiet"):
        value.direct(v, (50, 50))
    with pytest.raises(ValueError, match="unmasked"):
        value.direct(
            replace(v, board=tuple(-8 if r == -13 else r for r in v.board)), (50, 15)
        )
    with pytest.raises(ValueError, match="unmasked"):
        value.vector(
            [-8 if r == -13 else r for r in m.board], tuple(m.history), m.quiet
        )


def test_first_milestones_do_not_use_later_moves():
    own, f, h = fixture()
    a = probe.firsts(own, f, h + [[0, 50, 15, 0, -1, -1], [1, 38, 43, 0, -1, -1]])
    b = probe.firsts(own, f, h + [[0, 50, 15, 0, -1, -1], [1, 10, 53, 1, -1, -1]])
    assert "two" in a and a == b


def test_training_cutoff_matches_engine_observations_in_both_seats():
    import random

    from junqi._engine import Game, formation

    b = formation(0, 10)
    game = Game(b, 0)
    rng = random.Random(12)
    h, counts = [], [[], []]
    while not game.is_terminal():
        side = game.current_player()
        h.append(game.step(rng.choice(game.get_legal_actions())))
        if not game.is_terminal():
            counts[side].append(train.mobile(game.get_observation(side)[0], 0))
    assert game.get_rewards()[0] == 1
    assert all(7 in row and max(row) > 7 for row in counts)
    n, m = (sum(k <= 7 for k in row) for row in counts)
    examples = train.examples({"board": b, "first": 0, "events": h, "score": 1})
    assert [y for _, y in examples] == [3] * n + [0] * m
    swapped = train.examples(
        {
            "board": [-x for x in b[::-1]],
            "first": 1,
            "events": [list(challenge119.reverse(e)) for e in h],
            "score": 0,
        }
    )
    assert swapped == examples[n:] + examples[:n]


def test_train_and_eval_groups_are_distinct(tmp_path):
    assert games.layouts() == [816, 912, 96]
    p = tmp_path / "empty"
    p.write_text("")
    with pytest.raises(ValueError, match="training"):
        next(train.inputs(p))
    with pytest.raises(ValueError, match="cohort"):
        probe.run(None, p, "train", None)


@pytest.mark.parametrize("classes", [3, 4])
def test_normalized_probabilities_and_draw_mass(classes, tmp_path):
    net = value.Net(classes)
    with torch.no_grad():
        for param in net.parameters():
            param.zero_()
    rows = [[0.0] * value.WIDTH]
    with pytest.raises(ValueError, match="inference"):
        value.predict([net], rows)
    p = value.predict([net.eval()], rows)
    expected = torch.tensor([[1 / classes, (classes - 2) / classes, 1 / classes]])
    torch.testing.assert_close(p, expected)
    path = tmp_path / "models.pt"
    torch.save([net.state_dict()] * len(value.SEEDS), path)
    torch.testing.assert_close(value.predict(value.restore(path), rows), expected)


def test_terminal_results_override_the_network_and_gains_are_antisymmetric(monkeypatch):
    a, b = (1,), (2,)
    paths = {(i, j): ((), (0.5, float(j))) for i in range(12) for j in (0, 1)}
    monkeypatch.setattr(
        value,
        "predict",
        lambda nets, x: torch.tensor([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]),
    )
    p = search.probabilities(None, ((a, b), paths))
    assert search.gain(p["direct"]) == -1 and search.gain(p["two"]) == 0
    assert search.gain(p["four"]) == 1
    assert search.gain(p["four"][::-1]) == -1
    paths.pop((2, 1))
    with pytest.raises(ValueError, match="incomplete"):
        search.probabilities(None, ((a, b), paths))


def test_report_uses_probability_of_each_outcome():
    rows = [[1.0, 0.5]] * 12
    p = report.prior(rows)
    assert p == [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]]
    assert report.metrics(np.array([[1.0, 0.5]]), np.asarray([p])) == {
        "draws": 1.0,
        "draw_brier": 0.0,
        "brier": 0.0,
        "mse": 0.0,
    }
    with pytest.raises(ValueError, match="bad prior"):
        report.prior(rows[:-1])
    with pytest.raises(ValueError, match="probabilities"):
        report.valid([p[0], [0, 0, 0.8]])


def test_seed_comparison_rejects_repeated_seed(tmp_path):
    labels, main, extra = [tmp_path / name for name in ("labels", "main", "extra")]
    obj = {"group": "151", "game": 9, "at": 54, "offer": {}, "seed": 15001}
    for path in (labels, main, extra):
        path.write_text(json.dumps(obj) + "\n")
    with pytest.raises(ValueError, match="unexpected batch"):
        seeds.compare("151", labels, main, extra)


@pytest.mark.skipif(
    not all((ROOT / name).is_file() for name in challenge119.FILES),
    reason="frozen player",
)
def test_cached_critic_inputs_are_invariant_to_hidden_substitution_and_order(
    monkeypatch,
):
    torch.set_num_threads(1)
    base = challenge140.load()[1].player
    actor, nets = base.actor, base.base.nets
    own, f, h = fixture()
    v = reconstruct(own, 0, f, h)
    q = outlast.propose(actor, v, (50, 15))
    assert q.move == (50, 46)
    boards = search.paired.sample(actor, nets, v, count=2)
    assert boards[0] != boards[1]
    monkeypatch.setattr(search.paired, "COUNT", 2)
    monkeypatch.setattr(search.paired, "sample", lambda *a, **k: boards)
    a = search.explore(actor, nets, v, q, audit=runner.mirror(f, h, q))
    for b in boards:
        for args in runner.audit.unchanged(v, b, f, h):
            u = reconstruct(*args)
            assert u == v and value.direct(v, q.old) == value.direct(u, q.old)
    assert a == search.explore(actor, nets, v, q, backwards=True)
    assert len(a[1]) == 4


def test_open_three_move_flag_route_must_not_be_abandoned():
    from junqi.search import quiet_tempo as tempo

    own, f, h = fixture()
    v = reconstruct(own, 0, f, h)
    q = outlast.Rescue((50, 15), (50, 46), 1, True)
    assert tempo.routes(v, q) == (3, 4)
    assert not tempo.Contact(None, None)(None, v, q)
    assert not tempo.Preserve(lambda *_: True)(None, v, q)
    assert tempo.capture((1, 10, 15, 3, -1, -1), 15)
    assert not tempo.capture((1, 10, 15, 2, -1, -1), 15)
    assert not tempo.capture((1, 10, 15, 1, -1, -1), 10)
    assert not tempo.capture((), 15)


def test_route_respects_the_draw_clock_and_occupied_entrance():
    from junqi.search import quiet_tempo as tempo

    board = [0] * 60
    board[1] = -12
    board[6] = 4
    assert tempo.distance(board, {1: {12}}, 1, 68) == 1
    assert tempo.distance(board, {1: {12}}, 1, 69) == 4
    board[6] = -13
    board[7] = 4
    board[0] = board[2] = -13
    known = {1: {12}, 6: {11, 3}, 0: {11}, 2: {11}}
    assert tempo.distance(board, known, 1, 0) == 4
    assert tempo.distance(board, known, 1, 0, speculative=True) == 2
    known[6] = {11}
    assert tempo.distance(board, known, 1, 0, speculative=True) == 4


@pytest.mark.skipif(
    not all((ROOT / name).is_file() for name in challenge119.FILES),
    reason="frozen player",
)
@pytest.mark.parametrize("name,expected", [("151-96", True), ("140b-52", False)])
def test_rescue_the_battalion_but_keep_the_engineer_sacrifice(name, expected):
    from junqi.search import quiet_tempo as tempo

    torch.set_num_threads(1)
    base = challenge140.load()[1].player
    r = json.loads((ROOT / "tests/quiet151.json").read_text())[name]
    own = [0] * 30 + r["own"]
    v = reconstruct(own, 0, r["first"], r["events"])
    q = outlast.propose(base.actor, v, tuple(r["old"]))
    assert q.move == tuple(r["move"])
    # These cases use the terminal fallback, never the learned weights.
    assert tempo.Contact(base.base.nets, None)(base.actor, v, q) is expected


@pytest.mark.parametrize("side,winner,score", [(0, 0, 1.0), (1, 0, 0.0), (1, 2, 0.5)])
def test_score_is_always_the_computers(monkeypatch, tmp_path, side, winner, score):
    from types import SimpleNamespace

    replies = probe.replies
    monkeypatch.setattr(
        replies.challenge114, "load", lambda: (None, SimpleNamespace(digest="demo"))
    )
    monkeypatch.setattr(replies, "replay", lambda _: None)
    own, f, h = fixture()
    from junqi.challenge119 import reverse

    data = {
        "initial": [-x for x in own[::-1]] if side else own,
        "side": 1 - side,
        "first": f ^ side,
        "events": list(map(reverse, h)) if side else h,
        "players": ["human", "a"] if side else ["a", "human"],
        "result": [winner, "demo"],
        "consent": 1,
        "code": "94442e86097b08df",
        "model": replies.challenge114.TAG,
        "weights": "demo",
    }
    path = tmp_path / "example.json"
    path.write_text(json.dumps(data))
    actual = list(replies.volunteered(tmp_path, scored=True))
    assert len(actual) == 1
    a, b, c, y = actual[0]
    assert (a, b, list(map(list, c)), y) == (own, f, h, score)
    data["players"].reverse()
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="seat"):
        list(replies.volunteered(tmp_path, scored=True))
