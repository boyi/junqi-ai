"""Paired returns are training targets, never policy inputs."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from junqi.challenge119 import reverse
from junqi.envs.game import View, bucket, private_setup, reconstruct
from junqi.models import assault
from junqi.models.choice_belief import distribution
from junqi.models.policy import encode
from junqi.search.evidence import Evidence
from junqi.search.matched import complete
from junqi.search.sampling import Sampler
from junqi.search.tree import Simulation
from scripts import assault_arena as arena
from scripts import assault_games as games
from scripts import assault_report, fit_assault
from scripts.crossed_pairs import identity

MODEL = Path("configs/assault123.json")
LOCAL = pytest.mark.skipif(
    not games.BASE.exists() or not games.BELIEF.exists(), reason="local models"
)


def fixture():
    b = [0] * 60
    b[58], b[9], b[8], b[4], b[19] = 12, 7, -13, -13, 1
    return View(tuple(b), (False,) * 60, 0, ((9, 8), (9, 4), (19, 8), (9, 14)))


def test_splits_and_reflections():
    seen = set()
    for split, allowed in [("train", range(8)), ("dev", [8]), ("test", [9])]:
        group = next(games.blocks(split, 32, 432))
        assert group == next(games.blocks(split, 32, 432))
        assert len({families for _, families, _ in group}) == 16
        for _, _, b in group:
            for half in (b[30:], [-x for x in b[:30][::-1]]):
                assert bucket(half) in allowed
                assert identity(half) not in seen
                seen.add(identity(half))
    with pytest.raises(ValueError):
        list(games.blocks("dev", 33, 1))


def test_no_second_officer_gamble_and_no_reopening_mask():
    v = fixture()
    assert assault.candidates(v, [0.5, 0.3, 0.2, 0]) == (0, 2)
    assert assault.candidates(v, [1, 0, 0, 0]) is None
    assert assault.candidates(v, [0.4, 0.2, 0, 0.4]) == (0, 3)
    b = list(v.board)
    b[3] = -12
    win = replace(v, board=tuple(b), actions=v.actions + ((9, 3),))
    assert assault.candidates(win, [0.5, 0.3, 0.2, 0, 0]) is None
    b[8] = -11
    with pytest.raises(ValueError, match="unmasked"):
        assault.choose(replace(v, board=tuple(b)), [0.5, 0.3, 0.2, 0], None, None)
    with pytest.raises(ValueError):
        assault.candidates(v, [1])


def test_expectation_mixes_opposite_conditional_values():
    net = assault.Advantage()
    with torch.no_grad():
        for p in net.parameters():
            p.zero_()
        net.body[-1].bias.copy_(torch.tensor([0.0, 1.0, -1.0]))
    x = torch.zeros(2, assault.WIDTH)
    d, logit, lost, won = net(x)
    assert torch.allclose(d, torch.zeros_like(d))
    assert (lost > 0).all() and (won < 0).all() and (logit == 0).all()
    good = net.objective(x, torch.tensor([1.0, -1.0]), torch.tensor([0.0, 1.0]))
    bad = net.objective(x, torch.tensor([1.0, -1.0]), torch.tensor([1.0, 0.0]))
    assert good < bad
    good.backward()
    assert net.body[-1].bias.grad.isfinite().all()


def test_weights_round_trip_and_rejection():
    state = json.loads(MODEL.read_text())
    seed = torch.random.get_rng_state()
    net = assault.restore(state)
    assert torch.equal(torch.random.get_rng_state(), seed)
    x = torch.randn(12, assault.WIDTH, generator=torch.Generator().manual_seed(0))
    d, _, a, b = net(x)
    assert torch.all(d >= torch.minimum(a, b)) and torch.all(d <= torch.maximum(a, b))
    state["body.4.bias"][1] = float("nan")
    with pytest.raises(ValueError, match="nonfinite"):
        assault.restore(state)


def test_labels_are_separate_and_duplicate_half_fails(tmp_path):
    b = next(games.blocks("train", 32, 32))[0][2]
    c = {
        "first": 1,
        "side": 0,
        "t": 1,
        "x": [0] * assault.WIDTH,
        "result": 1,
        "attack": 0,
        "other": 1,
    }
    row = {"board": b, "cases": [c]}
    f = tmp_path / "sample"
    f.write_text(json.dumps(row))
    x, _, _, _ = fit_assault.read([f], "train", set())
    with pytest.raises(ValueError, match="split"):
        fit_assault.read([f], "test", set())
    with pytest.raises(ValueError, match="overlap"):
        fit_assault.read([f, f], "train", set())
    c.update(attack=1, other=0, result=2)
    f.write_text(json.dumps(row))
    assert torch.equal(x, fit_assault.read([f], "train", set())[0])
    c["attack"] = 2
    f.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="invalid"):
        fit_assault.read([f], "train", set())


def test_opening_reconciliation_and_missing_seat():
    row = {
        "n": 0,
        "families": ["a", "b"],
        "board": [0] * 60,
        "cases": [{"side": 0, "first": 0, "t": 2, "attack": 0, "other": 1}],
    }
    line = {
        "n": 0,
        "families": ["a", "b"],
        "first": 0,
        "setup": arena.fingerprint(row["board"]),
        "outcomes": [[0, 1, []], [1, 0, [[2, True]]], [1, 0, [[2, True]]]],
    }
    assault_report.check(row, line, [True])
    with pytest.raises(ValueError, match="disagrees"):
        assault_report.check(row, line, [False])
    with pytest.raises(ValueError, match="initiative"):
        arena.summary([line, line])
    with pytest.raises(ValueError, match="boards"):
        assault_report.check(row, dict(line, setup="other"), [True])


@LOCAL
def test_hidden_substitutions_and_rotation_keep_logits_and_choice():
    arena.setup(MODEL)
    group = next(games.blocks("dev", 32, 12302))[1:2]
    record = games.arena.play_batch([group[0][2]], "plain")[1]
    t, v, _ = next(games.first(record, 0))
    own = private_setup(record["initial"], 0)
    u = reconstruct(own[::-1], 1, 0, [reverse(e) for e in record["events"][:t]])
    assert u == v
    actor = games.arena.players["plain"]

    def detail(v):
        p = actor(encode([v], informed=True))[0].softmax(0).tolist()
        pair = assault.candidates(v, p)
        assert pair
        return (
            p,
            assault.inputs(v, p, pair, games.nets),
            assault.choose(v, p, games.nets, arena.model),
        )

    original = detail(v)
    ev = Evidence(v.history, stable_sampling=True)
    sampler = Sampler(ev, [[1.0] * 12 for _ in range(25)])
    worlds = complete(
        v, sampler, distribution(games.nets, v.history).tolist(), seed=12344, count=8
    )
    assert len({tuple(b) for b in worlds}) >= 2
    for b in worlds:
        w = Simulation(b, v.history).decision()
        assert w == v and detail(w) == original


@LOCAL
def test_full_games_match_forced_fork_labels_in_both_seats():
    arena.setup(MODEL)
    group = next(games.blocks("dev", 32, 12302))[:4]
    cases = games.batch(group)
    rows = arena.batch(group)
    for k, r in enumerate(cases):
        d = [
            arena.model(torch.tensor(c["x"], dtype=torch.float32))[0].item() > 0
            for c in r["cases"]
        ]
        for res in rows[k * 2 : k * 2 + 2]:
            assault_report.check(r, json.loads(json.dumps(res)), d)


@LOCAL
def test_fast_player_equals_the_arena_in_both_seats():
    from junqi.agents.assault import Player

    arena.setup(MODEL)
    agent = Player()
    group = next(games.blocks("dev", 32, 12302))[1:4]
    for seat in (0, 1):
        for rec, decisions in arena.play(group, seat)[2::3]:
            state = None
            own = private_setup(rec["initial"], seat)
            for t, e in enumerate(rec["events"]):
                if e[0] == seat:
                    m, state = agent.step(
                        own, seat, rec["first"], rec["events"][:t], state
                    )
                    assert m == tuple(e[1:3])
            assert state == len(decisions)
    with pytest.raises(ValueError, match="game counter"):
        agent.step(own, seat, rec["first"], [], 4)
