"""Regression checks for sampled identities, private observations and search."""

from dataclasses import replace
from pathlib import Path
from random import Random

import pytest
import torch

from junqi._engine import Game, formation
from junqi.agents.inference import probabilities
from junqi.envs.game import Memory, deal, private_setup, reconstruct, rotate
from junqi.models.informed import assess
from junqi.models.policy import load_actor
from junqi.search.evidence import Evidence, ORIGINS, combat, turns
from junqi.search.sampling import Sampler, opening
from junqi.search.selfplay import generate
from junqi.search.train import train
from junqi.search.tree import Simulation
from junqi.training.games import Table, play
from junqi.training.storage import records
from junqi.web.service import BUNDLED, Service


@pytest.fixture(
    scope="module", params=["TACTIC-005", "TACTIC-006", "TACTIC-007", "TACTIC-008", "TACTIC-009", "TACTIC-010", "TACTIC-012"]
)
def actor(request):
    torch.set_num_threads(1)
    return load_actor(BUNDLED[request.param])


def test_combat_and_railroad_constraints():
    for a in range(1, 11):
        for d in range(1, 13):
            board = [0] * 60
            board[6], board[1] = a, -d
            assert combat(a, d) == Game.position(board, 0).step((6, 1))[3]
    assert turns(28, 53, set())  # Same file without a direct rail.
    assert turns(25, 29, {27})
    assert not turns(25, 29, set())
    assert not turns(7, 11, set())
    e = Evidence([(1, 25, 30, 1, 8, -1, -1), (0, 31, 30, 3, 10, -1, 1)])
    assert e.options[25] == {9} and 25 not in e.location
    assert e.options[1] == {12}
    assert all(9 not in e.options[i] for i in ORIGINS if i != 25)


def test_every_sample_replays_including_losses_draw_clock_and_flags():
    rng = Random(217)
    for first in (0, 1):
        initial = deal(rng, "dev", "advanced", "screen")
        g = Game(initial, first)
        memories = [Memory(private_setup(initial, p), p, first) for p in (0, 1)]
        for k in range(400):
            if g.is_terminal():
                break
            p = g.current_player()
            if k % 9 == 0:
                v = memories[p].decision()
                canonical = [-r for r in initial[::-1]] if p else initial
                assert opening(v) == private_setup(canonical, 0)
                clues = Evidence(v.history)
                assert all(-canonical[i] in clues.options[i] for i in ORIGINS)
                sampler = Sampler(clues, [[1.0] * 12] * len(ORIGINS))
                for _ in range(3):
                    board = opening(v)
                    for i, rank in sampler.draw(rng).items():
                        board[i] = -rank
                    sim = Simulation(board, v.history)
                    assert sim.decision() == v
                    sim.move(rng.choice(v.actions))
                    if not sim.game.is_terminal():
                        opp = sim.decision()
                        assert all(x >= 0 or x in (-12, -13) for x in opp.board)
                        assert opp == reconstruct(
                            private_setup(board, 1),
                            1,
                            first ^ p,
                            [[a, i, j, result, f, h] for a, i, j, result, _, f, h in sim.history],
                        )
            event = g.step(rng.choice(g.get_legal_actions()))
            for m in memories:
                m.push(event)


def test_only_visible_evidence_affects_search(actor):
    b = formation(8, 43)
    v = reconstruct(private_setup(b, 0), 0, 0, [])
    other = formation(8, 111)
    assert b[:30] != other[:30]
    w = reconstruct(private_setup(other, 0), 0, 0, [])
    p = probabilities(actor, v)
    assert p == probabilities(actor, w)
    assert p == pytest.approx(probabilities(actor, replace(v, actions=v.actions[::-1]))[::-1])
    assert sum(p) == pytest.approx(1.0)
    original = probabilities(load_actor(BUNDLED["TACTIC-004"]), v)
    assert p != pytest.approx(original)


def test_search_honours_forced_moves(actor):
    games = records(Path(__file__).resolve().parents[1] / "examples/TACTIC-003-cases/replay.jsonl")
    for rec, step in zip(games, [38, 32, 35, 35, 34], strict=True):
        event = rec["events"][step - 1]
        p = event[0]
        v = reconstruct(
            private_setup(rec["initial"], p), p, rec["first"], rec["events"][: step - 1]
        )
        probs = probabilities(actor, v)
        assert probs[v.actions.index(rotate(event[1:3], p))] == 0.0
        assert sum(probs) == pytest.approx(1.0)
        assert all(allowed or weight == 0 for allowed, weight in zip(assess(v)[1], probs))


def test_batched_search_matches_live_play(actor):
    tables = [Table(i, formation(i, 8), i, ("a", "b")) for i in (0, 1)]
    play(tables, {"a": actor, "b": actor}, Random(13))
    for table in tables:
        for k, event in enumerate(table.events):
            p = event[0]
            v = reconstruct(private_setup(table.initial, p), p, table.first, table.events[:k])
            probs = probabilities(actor, v)
            assert probs[v.actions.index(rotate(event[1:3], p))] == pytest.approx(max(probs))


def test_training_and_web_smoke(tmp_path):
    data = tmp_path / "games.jsonl"
    policy = BUNDLED["TACTIC-004"]
    generate(policy, data, 8, 17)
    metrics = train(policy, data, tmp_path / "trained", epochs=1)
    assert len(metrics) == 1 and 0 <= metrics[0]["live_accuracy"] <= 1
    assert load_actor(tmp_path / "trained/actor.pt").informed
    api = Service(tmp_path)
    assert set(BUNDLED) <= set(api.catalog()["models"])
    game = api.handle(dict(op="new", model="TACTIC-005", side=0, first=1))
    state = api.handle(dict(op="begin", token=game["token"], reveal=True))
    assert len(state["events"]) == 1 and "opening" not in state
    assert all(x >= 0 or x in (-12, -13) for x in state["cells"])
