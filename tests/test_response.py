"""Only our setup and public events are saved in these fixtures."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from junqi.envs.game import reconstruct, rotate
from junqi.models import response as model
from junqi.models.ambush import WIDTH
from junqi.models.priority import Priority
from junqi.search import response
from junqi.search.recall import survey
from junqi.search.sampling import opening
from scripts.fit_response import examples, train
from scripts.recall_trial import verify
from scripts.response_rows import label
from scripts.response_trial import double


def case(name):
    path = Path(__file__).parent
    if name == "64":
        g = json.loads((path / "priority_flank.json").read_text())
    else:
        g = json.loads((path / "priority_views.json").read_text())[name]
    return (
        reconstruct([0] * 30 + g["own"], 0, g["events"][0][0], g["events"]),
        tuple(g["old"]),
        tuple(g["alt"]),
    )


@pytest.mark.parametrize("name", ["9", "15", "64", "238"])
def test_reply_geometry(name):
    v, a, b = case(name)

    def policy(u, _):
        return model.geometry(u, a), model.geometry(u, b)

    y = policy(v, None)
    verify(v, None, y, policy=policy)
    for m, rows in zip((a, b), y, strict=True):
        for rank, row in enumerate(rows, 1):
            if rank <= v.board[m[0]] or rank == 10:
                assert row == [0] * 4
            assert row[0] >= row[2] and row[0] >= row[3]
    # G3 can capture the battalion on G4 if the company fails.
    if name == "64":
        assert not y[0][6][0] and y[1][6][0]
        assert y[1][6][1] >= 4
    if name == "15":
        assert not any(row[0] for row in y[0])


def test_unmasked_board_rejected():
    v, a, _ = case("64")
    board = list(v.board)
    board[a[1]] = -7
    u = replace(v, board=tuple(board))
    with pytest.raises(ValueError, match="unmasked"):
        model.geometry(u, a)
    with pytest.raises(ValueError, match="unmasked"):
        response.decide(None, None, None, u, True)


def test_supervision_uses_replying_seat(monkeypatch):
    v, a, b = case("64")
    count = []

    def answer(actor, u):
        assert all(r >= 0 or r in (-13, -12) for r in u.board)
        assert u.board[59 - a[1]] == 7
        count.append(1)
        return rotate((32, 33), 1)

    monkeypatch.setattr("scripts.response_rows.choose", answer)
    samples = survey(v, 32, [7])
    assert samples
    army, _ = samples[0]
    assert label(None, army, v, a, model.geometry(v, a)) == (7, 0)
    assert label(None, army, v, b, model.geometry(v, b)) == (7, 1)
    assert len(count) == 1


def test_one_rank_posterior_and_exact_mask():
    torch.set_num_threads(1)
    v, a, b = case("64")
    x = torch.tensor(
        [
            model.features(
                [0.0] * 6 + [1.0] + [0.0] * (WIDTH - 7), model.geometry(v, m)
            )
            for m in (a, b)
        ]
    )
    header = torch.zeros((2, 8))
    header[:, 6] = 7
    header[1, 7] = 1
    rows = torch.cat((header, x), 1)
    with torch.random.fork_rng(devices=[]):
        net = model.Response()
        net.load_state_dict(train(rows, 106))
    rank, _ = net(x)
    torch.testing.assert_close(rank[0], rank[1])
    y = model.predict([net], x)
    assert y[0] == 0 and 0 < y[1] <= 1
    assert rank.softmax(1)[:, 6].eq(1).all()
    rows[0, 7] = 1
    with pytest.raises(ValueError, match="unsupported"):
        examples(rows)
    with pytest.raises(ValueError):
        model.predict([net], x * 0)


def test_same_proof_burden_and_risk():
    q = response.Challenge(
        (1, 2), True, ((True, True, False),) * 2, (0.01, 0.3), (0.04, 0.09)
    )
    assert q.allow("relative") and q.allow("learned") and not q.allow("geometry")
    assert not q._replace(holds=((True, True, True), q.holds[1])).allow("learned")
    assert q._replace(risk=(0.4, 0.25)).allow("learned")
    assert not q._replace(risk=(0.05, 0.12)).allow("learned")
    assert not any(q._replace(safe=False).allow(k) for k in response.MODES)
    with pytest.raises(ValueError):
        q.allow("other")


def test_double_requires_immediate_win_by_same_piece():
    lost = (0, 31, 32, 2)
    assert double([lost, (1, 32, 33, 1)]) == 1
    assert not double([lost, (1, 32, 33, 3)])
    assert not double([lost, (1, 30, 31, 1)])
    assert not double([lost])
    assert not double([(0, 31, 32, 3), (1, 32, 33, 1)])


def test_player_replays_colours_and_veto(monkeypatch, tmp_path):
    base = Path("experiments/061.pt")
    if not base.exists():
        base = Path("junqi/web/tactic061.pt")
    if not base.exists():
        pytest.skip("requires 061")
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        p = tmp_path / "priority.pt"
        w = tmp_path / "weights.pt"
        torch.save([Priority().state_dict()], p)
        torch.save([model.Response().state_dict()], w)
        player = response.ResponsePlayer(base, p, w)
    v, a, b = case("15")
    monkeypatch.setattr(
        response, "candidates", lambda actor, nets, u, m: {b: (1.0, 0.9)}
    )
    for side in (0, 1):
        own = opening(v)
        events = [[p, i, j, k, h, c] for p, i, j, k, _, h, c in v.history]
        if side:
            own = own[::-1]
            events = [
                [
                    1 - p,
                    *rotate((i, j), side),
                    k,
                    59 - c if c >= 0 else -1,
                    59 - h if h >= 0 else -1,
                ]
                for p, i, j, k, h, c in events
            ]
        args = (own, side, events[0][0], events)
        monkeypatch.setattr(model, "predict", lambda nets, x: torch.tensor([0.0, 0.4]))
        assert player.step(*args) == (rotate(a, side), True)
        monkeypatch.setattr(model, "predict", lambda nets, x: torch.tensor([0.0, 0.02]))
        assert player.step(*args) == (rotate(b, side), True)
        assert player.step(*args, True) == (rotate(a, side), True)


def test_probability_mass_uses_the_same_precision_as_the_contact_table():
    source = [0.0] * WIDTH
    source[6:10] = [0.1, 0.2, 0.6, 0.1]
    recorded = torch.tensor(source, dtype=torch.float32).tolist()
    geom = [[int(r in (7, 8, 9)), 0, 0, 0] for r in range(1, 11)]
    assert model.features(source, geom) == model.features(recorded, geom)


@pytest.mark.parametrize("name", ["479", "1102"])
def test_unresolved_defence_is_different_from_proved_loss(name):
    path = Path(__file__).with_name("response_traps.json")
    g = json.loads(path.read_text())[name]
    v = reconstruct([0] * 30 + g["own"], 0, g["events"][0][0], g["events"])
    old, alt = tuple(g["old"]), tuple(g["alt"])

    def evaluate(u, _):
        d = response.Defence(u)
        pair = [old, alt]
        holds = tuple(
            tuple(bool(d.check([m], k, True)) for k in (1, 2, 3)) for m in pair
        )
        assert holds == ((True, True, False),) * 2
        assert d.check(pair, 3, False) == {alt}
        q = response.Challenge(alt, True, holds, (0.0, 0.0), (0.0, 0.0))
        assert response.select(u, old, q, protect=False) == alt
        # Reversing the candidates must not reject an unresolved defence.
        reverse = q._replace(move=old)
        assert response.select(u, alt, reverse) == old
        return response.select(u, old, q)

    assert evaluate(v, False) == old
    verify(v, False, old, policy=evaluate)
