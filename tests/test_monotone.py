"""Independent coefficient checks and a masked two-mover reproduction."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from junqi import challenge119, challenge140
from junqi.challenge119 import reverse
from junqi.envs.game import reconstruct
from junqi.search import advantage, monotone
from scripts import rank_games, rank_late, rank_mine, rank_probe, rank_recheck

ROOT = Path(__file__).resolve().parents[1]


def fixture():
    data = json.loads((ROOT / "tests/trade_114.json").read_text())
    return [0] * 30 + data["own"], data["first"], data["events"]


def test_closed_form_ridge_and_odd_prediction():
    rng = np.random.default_rng(727)
    x, y = rng.normal(size=(80, 20)), rng.normal(size=80)
    w = np.linalg.solve(x.T @ x + 16 * np.eye(20), x.T @ y)
    assert monotone.solve(x, y, "ridge") == pytest.approx(w, abs=1e-12)
    for k in monotone.MODES:
        a = monotone.solve(x, y, k)
        assert monotone.solve(-x, -y, k) == pytest.approx(a)
        assert advantage.score(a, x[0]) == -advantage.score(a, -x[0])
        assert monotone.validate(a, k) == (tuple(a), 0.0)


def test_material_projection_penalizes_raw_coefficients():
    # Orthonormal design. Project (0,-3,-3) onto gain >= -local-global
    # in ordinary coefficient space. The solution is (2,-1,-1).
    x = np.eye(20)
    y = np.zeros(20)
    y[13:15] = -3
    y[8] = 1
    y[7] = -1
    y[1] = 4
    y *= 17
    assert monotone.solve(x, y, "ridge")[8] == pytest.approx(1)
    assert monotone.solve(x, y, "loss")[7:9] == pytest.approx([-1, 0])
    signed = monotone.solve(x, y, "signed")
    assert signed[12:15] == pytest.approx([0, -3, -3])
    with pytest.raises(ValueError):
        monotone.validate(signed, "net")
    w = monotone.solve(x, y, "net")
    assert w[12:15] == pytest.approx([2, -1, -1])
    assert w[1] == pytest.approx(4)
    assert w[7:9] == [0, 0]
    for local in (0, 0.5, 1):
        for total in (0, 0.5, 1):
            d = np.zeros(20)
            d[8] = 0.5
            d[12:15] = [-1, -local, -total]
            assert advantage.score(w, d) <= 1e-10


def test_invalid_inputs():
    with pytest.raises(ValueError):
        monotone.basis("unknown")
    for w in ([0.0] * 19, [np.nan] * 20, [4.1] * 20):
        with pytest.raises(ValueError):
            monotone.validate(w, "net")
    for x, y in ((np.eye(20), [0]), ([[np.inf] * 20], [0]), ([], [])):
        with pytest.raises(ValueError):
            monotone.solve(x, y)
    for i in (6, 8, 13, 14):
        bad = np.zeros(20)
        bad[i] = 0.1
        with pytest.raises(ValueError):
            monotone.validate(bad, "net")


def test_ranker_does_not_change_the_opponent():
    opponent = SimpleNamespace(search=object())
    with pytest.raises(ValueError):
        rank_games.Trial(opponent, SimpleNamespace(actor=opponent))
    trial = rank_games.Trial(
        opponent, SimpleNamespace(actor=SimpleNamespace(search=object()))
    )
    assert trial.actor is opponent


def test_mining_rotates_both_sides_before_representation():
    own, f, h = fixture()
    move = [0, 5, 7, 2, -1, -1]
    a = list(rank_mine.positions(own, 0, f, h + [move]))
    b = list(rank_mine.positions(own[::-1], 1, f ^ 1, [reverse(e) for e in h + [move]]))
    assert a == b and a
    assert len({n for n, v in a}) == len(a)
    assert all(2 <= n <= 6 and n == rank_mine.mobile(v.board, 0) for n, v in a)
    assert any(n == 2 for n, _ in a)


def test_archive_splits_and_two_batch_gate(tmp_path):
    path = tmp_path / "data"
    x = [1] + [0] * 19
    row = {
        "group": "150",
        "game": 1,
        "side": 0,
        "movers": 3,
        "scores": [1, 0],
        "x": x,
        "check": x,
        "attack": 1,
        "natural": True,
    }
    rows = [row, dict(row, side=1)]
    for sample in (
        rows + [row],
        [row],
        rows + [dict(row, group="151")],
        rows + [dict(row, game=2, scores=[-1, 1])],
    ):
        path.write_text("".join(json.dumps(r) + "\n" for r in sample))
        with pytest.raises(ValueError):
            rank_late.load(path, ["150"])
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert rank_late.load(path, ["150"]) == rows
    assert rank_late.pick(row, x)
    assert not rank_late.pick(dict(row, check=[0] * 20), x)
    risky = x.copy()
    risky[6] = 0.125
    assert not rank_late.pick(dict(row, x=risky), x)
    report = rank_late.compare(rows, x, [0] * 20)
    assert (report["blocks"], report["worse"], report["delta"]) == (1, 2, -2)


@pytest.mark.skipif(
    not all((ROOT / p).is_file() for p in challenge119.FILES),
    reason="frozen checkpoints",
)
@torch.no_grad()
def test_b1_ranker_rewards_losing_a_piece_to_remove_counter_risk():
    torch.set_num_threads(1)
    player = challenge140.load()[1].player
    actor = player.actor
    own, f, h = fixture()
    v = reconstruct(own, 0, f, h)
    ev, p, g, dist = rank_mine.context(actor, v)
    pair = advantage.shortlist(v, g, dist)
    assert pair == ((5, 6), (5, 7))
    assert rank_probe.assess(actor, v) == ((5, 7), True, True)
    w, _ = actor.search.advantage
    for tag, loss in ((advantage.PROPOSAL, 0.875), (advantage.CHECK, 1)):
        d = advantage.features(actor, v, ev, p, dist, pair, tag)
        assert (d[7], d[8], d[9]) == (0, loss, 1 - loss)
        assert d[12] < 0 and d[12:15] == pytest.approx([d[12]] * 3)
        assert advantage.score(w, d) > 0 and sum(w[12:15]) < 0 and w[8] > 0
        # Any valid net model removes the mechanical material bonus here.
        new = monotone.solve(np.eye(20), np.asarray(w) * 17)
        assert np.dot(new[12:15], d[12:15]) <= 1e-10 and new[8] <= 0


def test_deep_checks_include_equal_rollout_labels_and_both_models():
    x = [1] + [0] * 19
    alt = [0, 1] + [0] * 18
    rows = [
        {
            "natural": True,
            "game": 1,
            "group": "143",
            "x": z,
            "check": z,
            "scores": [0.5, 0.5],
        }
        for z in (x, alt, [0] * 20)
    ]
    rows.append(dict(rows[0], natural=False))
    data = {("143", 1): object()}
    jobs = list(rank_recheck.jobs(rows, [[0] * 20, x, alt], data))
    assert [a[-1] for a in jobs] == [[0, 1, 0], [0, 0, 1]]
