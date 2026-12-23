"""Counterfactual fitting, hidden boards and a two-turn flag race."""

from dataclasses import replace
from random import Random
from types import SimpleNamespace

import pytest
import torch

from junqi._engine import Game, formation
from junqi.agents.inference import probabilities
from junqi.audit_tactics import inspect_deep
from junqi.envs.game import View, deal, private_setup, reconstruct
from junqi.models.policy import load_actor
from junqi.search.evidence import ORIGINS, Evidence
from junqi.search.guard import Guard
from junqi.search.sampling import Sampler, opening
from junqi.search.selfplay import generate
from junqi.search.tree import Simulation
from junqi.training.branches import batch, check_game, propose
from junqi.training.rerank import BASE, train
from junqi.training.storage import append, records


def test_fit_and_masked_inference(tmp_path):
    games, pairs = tmp_path / "games", tmp_path / "pairs"
    generate(BASE.with_name("informed.pt"), games, 16, 19)
    policy = load_actor(BASE)
    rows = batch(policy, list(records(games)), 1, 9)
    assert rows and all(set(row["scores"]) <= {0, 0.5, 1} for row in rows)
    append(pairs, rows)
    metrics = train(games, pairs, tmp_path / "model", epochs=1)
    assert metrics[0]["n"] == sum(row["game"] == 1 for row in rows)
    torch.set_num_threads(1)
    model = load_actor(tmp_path / "model/actor.pt")
    assert model.search.intercept and model.search.reranker is not None
    views = [reconstruct(private_setup(formation(8, i), 0), 0, 0, []) for i in (43, 111)]
    assert propose(policy, views[0], Random(7)) == propose(policy, views[1], Random(7))
    p = probabilities(model, views[0])
    assert p == probabilities(model, views[1])
    assert sum(p) == pytest.approx(1)
    v = replace(views[0], actions=views[0].actions[::-1])
    assert p == pytest.approx(probabilities(model, v)[::-1])
    for split in ("dev", "test"):
        with pytest.raises(ValueError, match="training self-play"):
            check_game({"players": ["a", "b"], "initial": deal(Random(5), split)})


def test_zero_predicted_probability_is_not_a_proof():
    b = [0] * 60
    b[58], b[57], b[59], b[47] = 12, 11, 11, 5
    b[52] = b[54] = -13
    action = (47, 52)
    v = View(tuple(b), (False,) * 60, 0, (action,))
    # If 52 is an engineer, the winning officer can protect 53.
    pred = {52: [0] * 8 + [1, 0, 0, 0], 54: [0, 1] + [0] * 10}
    for options in ({9}, {1, 9}):
        board = b.copy()
        board[52], board[54] = -min(options), -2
        guard = SimpleNamespace(
            possible=board, known={52: options, 54: {2}}, allowed={action}, forced=set()
        )
        breaches = set()
        assert Guard.exposure(guard, v, pred, breaches=breaches)[action] == 1
        assert (action in breaches) == (options == {9})


def test_rail_threat():
    # Seed 211003, game 7, before ply 42. Use only our setup and public events.
    own = [0] * 30 + [
        5,
        1,
        7,
        1,
        3,
        1,
        0,
        10,
        0,
        10,
        7,
        2,
        0,
        3,
        2,
        3,
        0,
        9,
        0,
        8,
        6,
        4,
        5,
        11,
        4,
        2,
        6,
        11,
        12,
        11,
    ]
    prefix = [
        (25, 30, 1),
        (32, 27, 2),
        (30, 31, 1),
        (47, 46, 0),
        (31, 33, 1),
        (35, 25, 0),
        (33, 38, 0),
        (25, 21, 0),
        (38, 44, 1),
        (49, 48, 0),
        (44, 54, 1),
        (40, 20, 1),
        (54, 53, 2),
        (20, 15, 3),
        (29, 34, 1),
        (39, 34, 3),
        (28, 53, 1),
        (52, 53, 1),
        (24, 54, 0),
        (53, 54, 3),
        (26, 51, 2),
        (45, 15, 0),
        (12, 11, 0),
        (50, 20, 0),
        (11, 15, 1),
        (46, 42, 0),
        (15, 20, 1),
        (42, 36, 0),
        (20, 50, 0),
        (36, 32, 0),
        (50, 51, 1),
        (32, 27, 1),
        (51, 56, 1),
        (27, 22, 1),
        (19, 54, 0),
        (48, 54, 1),
        (10, 45, 0),
        (54, 14, 1),
        (45, 50, 0),
        (55, 50, 3),
        (5, 50, 0),
    ]
    events = [(1 - i % 2, *a, -1, 1 if i == 12 else -1) for i, a in enumerate(prefix)]
    v = reconstruct(own, 0, 1, events)
    rotated = [(1 - p, 59 - i, 59 - j, c, 58 if f == 1 else -1, -1) for p, i, j, c, _, f in events]
    assert v == reconstruct(own[::-1], 1, 0, rotated)
    torch.set_num_threads(1)
    old = probabilities(load_actor(BASE), v)
    bad = (22, 17)
    assert v.actions[old.index(max(old))] == bad
    assert inspect_deep(v, bad)["avoidable_flag_in_two"] == 1
    policy = load_actor(BASE.with_name("intercept.json"))
    dist = probabilities(policy, v)
    best = v.actions[dist.index(max(dist))]
    assert dist[v.actions.index(bad)] == 0 and best == (14, 54)
    assert not inspect_deep(v, best)["exposed_flag_in_two"]
    evidence = Evidence(v.history)
    guard = Guard(v, evidence)
    assert guard.known[50] == set(range(1, 8)) | {10}
    sampler = Sampler(evidence, [[1.0] * 12] * len(ORIGINS))
    rng = Random(111)
    for _ in range(8):
        b = opening(v)
        for cell, rank in sampler.draw(rng).items():
            b[cell] = -rank
        for action in [bad, best]:
            sim = Simulation(b, v.history)
            assert probabilities(policy, sim.decision()) == pytest.approx(dist)
            sim.move(action)
            sim.game.step((50, 53))
            if action == best:
                assert sim.game.step((54, 53))[3] in (1, 3)
            else:
                for reply in sim.game.get_legal_actions():
                    game = Game.position(sim.game.get_global_state()[0], 0)
                    game.step(reply)
                    assert game.step((53, 58))[3] == 4
