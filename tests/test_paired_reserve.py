"""Paired forecasts may depend on public observations, never real enemy identities."""

import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from junqi import challenge119, challenge140
from junqi.envs.game import reconstruct
from junqi.models import paired_reserve as model
from junqi.search import outlast
from junqi.search import paired_frontier as early
from junqi.search import paired_reserve as sim
from scripts import paired_reserve_draws as draws
from scripts import paired_reserve_replies as replies
from scripts import paired_reserve_report as report
from scripts.branch_audit import unchanged

ROOT = Path(__file__).parents[1]


def fixture():
    r = json.loads((ROOT / "tests/outlast149.json").read_text())["149b-45"]
    own = [0] * 30 + r["own"]
    return own, r["first"], r["events"]


def test_record_projection_ignores_hidden_setup_and_future(tmp_path):
    own, first, h = fixture()
    a, b = tmp_path / "base", tmp_path / "pairs"
    key = {"group": "g", "game": 1}
    p = dict(key, at=len(h), offer={"old": [51, 53]})
    b.write_text(json.dumps(p) + "\n")

    def projected(rank, event, result):
        board = [-rank] * 30 + own[30:]
        g = dict(
            key,
            board=board,
            first=first,
            score=result,
            events=h + [[0, 51, 53, 0, -1, -1], event],
        )
        a.write_text(json.dumps(g) + "\n")
        return list(draws.forks(a, b))

    assert (
        projected(9, [1, 49, 9, 3, -1, -1], 1)
        == projected(1, [], 0)
        == [(("g", 1), own, first, h, (51, 53))]
    )
    b.write_text(json.dumps(dict(p, game=2)) + "\n")
    with pytest.raises(ValueError, match="wrong game"):
        projected(1, [], 0)


def test_no_unmasked_sample_or_pair():
    own, f, h = fixture()
    v = reconstruct(own, 0, f, h)
    exposed = replace(v, board=(-8, *v.board[1:]))
    with pytest.raises(ValueError, match="unmasked"):
        sim.sample(None, None, exposed)
    repeated = outlast.Rescue((51, 53), (51, 53), 1, False)
    with pytest.raises(ValueError, match="quiet candidates"):
        sim.simulate(None, None, v, repeated)


def test_protect_after_the_actual_reply(monkeypatch):
    own, first, h = fixture()
    v = reconstruct(own, 0, first, h + [[0, 9, 13, 0, -1, -1], [1, 49, 48, 0, -1, -1]])

    def rank(_, u):
        return [{(13, 7): 3, (51, 46): 2, (13, 19): 1}.get(m, 0) for m in u.actions]

    monkeypatch.setattr(sim, "probabilities", rank)
    monkeypatch.setattr(sim.active.p, "neural_prior", rank)
    policy = sim.policy(None)
    assert policy(v, 2, 4, False, False) == ((13, 7), False)
    assert policy(v, 2, 4, True, False) == ((13, 19), True)
    assert policy(v, 2, 4, False, False) == ((13, 7), False)


def test_reply_labels_account_for_exchanges_and_mines():
    own, f, h = fixture()
    v = reconstruct(own, 0, f, h)
    a = (0, 51, 53, 0, -1, -1)
    reply = (1, 49, 9, 3, -1, -1)
    assert sim.result(v, (a, reply), 0.5, True) == sim.Result(0.5, True, True, reply)
    assert not sim.result(v, (a, (1, 49, 59, 1, -1, -1)), 1, False).taken
    assert sim.result(v, (a,), 0, False).depleted
    assert not sim.result(v, (a,), 0.5, False).depleted


def test_paired_mean_and_consensus():
    def item(y):
        return sim.Result(y, False, False, ())

    rows = [(item(0), item(1)), (item(1), item(0.5)), *[(item(0.5), item(0.5))] * 10]
    x = sim.stats(rows)
    assert x[:3] == pytest.approx([1 / 24, 1 / 12, 1 / 12])
    assert model.decide("searched", -1, x[0])
    assert not model.decide("agree", -1, x[0])
    assert not model.decide("searched", 1, model.MARGIN)
    assert model.decide("agree", 0.25, 0.25)
    assert model.exposed([0, 0, 0, 0.5])
    assert not model.exposed([0, 0, 0, 0.49])
    assert not model.exposed([-0.1, 0, 0, 1])
    with pytest.raises(ValueError, match="incomplete"):
        sim.stats(rows[1:])


def test_nonnegative_calibration_refuses_inverse_feature():
    x = [[u, v] for u in (-1, 1) for v in (-1, 1)]
    y = [(v - u) / 2 for u, v in x]
    w = model.fit(x, y)
    np.testing.assert_allclose(w, [0, 0, 0.4], atol=1e-10)
    np.testing.assert_allclose(w, model.fit(x[::-1], y[::-1]))
    assert model.decide("calibrated", -0.1, 0.5, w)
    assert not model.decide("calibrated", 0.9, -0.5, w)
    with pytest.raises(ValueError, match="calibration"):
        model.predict(x, [0, -1, 1])
    with pytest.raises(ValueError, match="labels"):
        model.fit(x, [1])
    with pytest.raises(ValueError, match="features"):
        model.fit([[np.nan, 0]], [0])


def test_group_checks_and_replay():
    assert report.check_layouts() == [816, 768, 144]
    with pytest.raises(ValueError, match="training"):
        report.fit([{"group": "150"}])
    base = {"group": "150", "game": 5, "at": 150}
    case = dict(base, base=0.5, score=1, fast=[-0.25], searched=[0.25])
    record = dict(base, changed=True, score=1)
    report.verify([case], [record])
    with pytest.raises(ValueError, match="disagree"):
        report.verify([case], [dict(record, score=0.5)])
    assert report.reply_error([[1, 2], [1, 3]], [1, 3]) == 0.5
    assert report.reply_error([[], []], []) == 0


@pytest.mark.skipif(
    not all((ROOT / name).is_file() for name in challenge119.FILES),
    reason="140 requires frozen weights",
)
def test_same_sampling_and_both_physical_memories(monkeypatch):
    torch.set_num_threads(1)
    base = challenge140.load()[1].player
    actor, nets = base.actor, base.base.nets
    own, f, h = fixture()
    v = reconstruct(own, 0, f, h)
    q = outlast.propose(actor, v, (51, 53))
    assert q.move == (9, 13) and not q.extra
    boards = sim.sample(actor, nets, v, count=3)
    assert len({tuple(b) for b in boards}) == 3
    for b in boards:
        for args in unchanged(v, b, f, h):
            u = reconstruct(*args)
            assert sim.sample(actor, nets, u, count=3) == boards
    monkeypatch.setattr(sim, "sample", lambda *_: boards)
    mirror = draws.mirror(f, h, v, q)
    runs = sim.simulate(actor, nets, v, q, audit=mirror)
    boards.reverse()
    swapped = sim.simulate(actor, nets, v, q, depths=(4, 0), audit=mirror)
    for depth in runs:
        assert runs[depth] == swapped[depth][::-1]
        assert not any(z.depleted for _, z in runs[depth])


def test_sampled_reply_score_calibration_and_render():
    from scripts import paired_reserve_study as study

    def entry(a, b):
        return [a, b, False, False, [1, 49, 48, 0, -1, -1], []]

    x = report.unpack([entry(0.5, 1)] * 12)
    assert x == [0.5, 1, 0, 0, 0, 0.5]
    with pytest.raises(ValueError, match="paired outcome"):
        report.unpack([entry(0, 1.5)] * 12)
    text = study.page([])
    assert text.count('id="jump"') == 1
    assert 'id="candidate"' not in text
    assert "duel-140.html" in text and "不会上传" in text
    assert "const games = [];" in text and "function compareArmy" in text


def test_predeclared_gate_does_not_need_terminal_label(monkeypatch):
    rows = [(sim.Result(0.5, True, False, ()), sim.Result(0.5, False, False, ()))] * 12

    def simulate(actor, nets, v, q, *, depths):
        assert depths == (4,)
        return {4: rows}

    monkeypatch.setattr(sim, "simulate", simulate)
    assert not model.Gate(None)(None, None, None)
    assert model.Gate(None, mode="exposed")(None, None, None)
    rows[0] = (rows[0][0], replace(rows[0][1], score=1))
    assert model.Gate(None)(None, None, None)


def test_early_exit_never_changes_a_tie_or_majority():
    for bits in range(1 << sim.COUNT):
        flags = [bool(bits & (1 << k)) for k in range(sim.COUNT)]
        expected = sum(flags) * 2 >= sim.COUNT
        answer, n = early.majority(iter(flags))
        assert answer == expected
        assert 6 <= n <= 12
        assert early.majority(iter(flags[:n])) == (answer, n)
        assert early.majority(reversed(flags))[0] == answer
    with pytest.raises(ValueError, match="missing"):
        early.majority([True] * 5)


def test_stop_before_searching_the_third_own_move(monkeypatch):
    from types import SimpleNamespace

    v = SimpleNamespace(history=(), actions=[(3, 6), (4, 7)])

    def short(count):
        states = [
            v,
            v,
            SimpleNamespace(actions=[(3, 6)] if count == 1 else v.actions),
            v,
            v,
        ]

        class Sim:
            def __init__(self, *_):
                self.game = self
                self.n = 0

            def is_terminal(self):
                return False

            def current_player(self):
                return self.n % 2

            def decision(self):
                return states[self.n]

            def move(self, m):
                self.n += 1

        monkeypatch.setattr(early, "Simulation", Sim)
        calls = []

        def step(u, ply, *args):
            calls.append(ply)
            return u.actions[0], False

        out = early.low(step, v, SimpleNamespace(old=(3, 6)), None)
        return out, calls

    assert short(1) == (True, [1])
    assert short(2) == (False, [1, 2, 3])


def test_categorical_score_distinguishes_guesses_from_support():
    board = [0] * 60
    board[12] = 1
    a, b = (11, 12), (11, 16)
    dist = Counter({a: 0.25, b: 0.75})
    assert replies.metrics(dist, a, board) == pytest.approx(
        (1.125, 1, 0, 0.25, 0.25, 0.5625)
    )
    assert replies.metrics(dist, b, board) == pytest.approx(
        (0.125, 1, 1, 0.75, 0.25, 0.0625)
    )
    assert replies.metrics(Counter({(): 1}), b, board) == pytest.approx(
        (2, 0, 0, 0, 0, 0)
    )
    with pytest.raises(ValueError, match="response mass"):
        replies.metrics(Counter({a: 1.2}), a, board)


def test_predict_before_reading_the_reply(monkeypatch):
    own, first, h = fixture()
    start = next(i for i, e in enumerate(h) if e[0] == 0 and e[3] == 0)
    earlier = h[: start + 1]
    reply = h[start + 1]
    move = tuple(reply[1:3])
    seen = []

    def predict(player, v, old):
        assert not v.board[old[1]] and len(v.history) == start
        seen.append(old)
        return {name: Counter({move: 1}) for name in replies.MODES}

    monkeypatch.setattr(replies, "player", object(), raising=False)
    monkeypatch.setattr(replies, "forecast", predict)
    scores = replies.evaluate((own, first, earlier + [reply]))
    assert scores["n"] == 1 and scores["searched", 0] == 0
    assert seen == [tuple(h[start][1:3])]
    assert replies.evaluate((own, first, earlier)) == Counter()


def test_volunteer_filter_and_opposite_seat(monkeypatch, tmp_path):
    from types import SimpleNamespace

    own, f, h = fixture()
    monkeypatch.setattr(
        replies.challenge114, "load", lambda: (None, SimpleNamespace(digest="test"))
    )
    monkeypatch.setattr(replies, "replay", lambda _: None)
    rec = {
        "consent": 1,
        "weights": "test",
        "code": "94442e86097b08df",
        "model": replies.challenge114.TAG,
        "result": 1,
        "initial": [-a for a in reversed(own)],
        "events": list(map(replies.reverse, h)),
        "first": f ^ 1,
        "side": 0,
    }
    for i, extra in enumerate(
        [{}, {"weights": "different"}, {"consent": 0}, {"code": "other"}]
    ):
        (tmp_path / f"{i}.json").write_text(json.dumps({**rec, **extra}))
    assert list(replies.volunteered(tmp_path)) == [(own, f, list(map(tuple, h)))]


def test_adapting_to_prior_replies_matches_batch_ridge_and_resets():
    state = replies.Adapt()
    board = [0] * 60
    board[12] = 1
    a, b, c = (11, 12), (11, 16), (11, 6)
    u = Counter({a: 0.25, b: 0.5, c: 0.25})
    s = Counter({a: 1})
    before = replies.mix(u, s, state.weight)
    assert before == Counter({a: 0.625, b: 0.25, c: 0.125})
    for actual in [a, b, b]:
        state.observe(u, s, actual, board)
    # Independently solve the stacked, regularised least squares problem.
    x = np.array([0.75, -0.5, -0.25, 0.75] * 3 + [1])[:, None]
    y = np.array([0.75, -0.5, -0.25, 0.75] + [-0.25, 0.5, -0.25, -0.25] * 2 + [0.5])
    assert state.weight == pytest.approx(np.linalg.lstsq(x, y, rcond=None)[0][0])
    assert replies.Adapt().weight == 0.5
    assert before == replies.mix(u, s, 0.5)
    for _ in range(30):
        state.observe(u, s, b, board)
    assert state.weight == 0
    assert replies.mix(u, s, state.weight) == u


def test_machine_controls_are_disjoint_windows(tmp_path):
    path = tmp_path / "controls"
    rows = [
        json.dumps(
            {
                "group": "150",
                "game": i,
                "board": [0] * 60,
                "first": i % 2,
                "events": [i],
            }
        )
        for i in range(1, 17)
    ]
    path.write_text("\n".join(rows))
    for offset in (0, 8):
        assert [h[0] for _, _, h in replies.controls(path, offset)] == list(
            range(offset + 1, offset + 9)
        )
    with pytest.raises(ValueError, match="offset"):
        replies.run(None, tmp_path, 1, 8)


@pytest.mark.skipif(
    not all((ROOT / name).is_file() for name in challenge119.FILES),
    reason="140 requires frozen weights",
)
@pytest.mark.parametrize(
    "game,old,alternative,accept",
    [
        ("141", (21, 16), (48, 44), True),
        ("158", (50, 15), (50, 46), False),
    ],
)
def test_keep_winning_attack_or_redeploy_from_public_prefix(
    game, old, alternative, accept
):
    torch.set_num_threads(1)
    base = challenge140.load()[1].player
    r = json.loads((ROOT / "tests/paired150.json").read_text())[game]
    own = [0] * 30 + r["own"]
    v = reconstruct(own, 0, r["first"], r["events"])
    q = outlast.propose(base.actor, v, old)
    assert q.move == alternative
    assert model.Gate(base.base.nets)(base.actor, v, q) is accept
