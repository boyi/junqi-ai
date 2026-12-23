"""Budgeted search compares masked legal actions on common enemy samples."""

from dataclasses import replace
from random import Random

import pytest
import torch

from junqi._engine import Game
from junqi.agents.inference import probabilities
from junqi.envs.game import Memory, deal, private_setup
from junqi.models.policy import load_actor
from junqi.search import coverage
from junqi.search.evidence import ORIGINS, Evidence
from junqi.search.sampling import Sampler, opening
from junqi.search.tree import Simulation
from junqi.web.service import BUNDLED


def test_deadline_keeps_real_wins_and_resets_on_contact():
    board = [0] * 60
    board[56], board[1], board[6] = 12, -12, 8
    assert coverage.one_ply(board, (6, 1), 69) == 1
    assert coverage.one_ply(board, (6, 5), 69) == 1  # blockade beats draw
    board[16] = -5
    assert coverage.one_ply(board, (6, 5), 69) == 0.5
    board[5] = -2
    result = coverage.one_ply(board, (6, 5), 69)
    assert result[5] == 8 and result[6] == 0 and result[-1] == -1


@pytest.mark.parametrize("side", [0, 1])
def test_screen_matches_replay_after_fights_and_uses_same_guesses(side):
    rng = Random(12021)
    initial = deal(rng, "dev", "advanced", "screen")
    g = Game(initial, side)
    mem = Memory(private_setup(initial, side), side, side)
    for _ in range(12):
        actions = g.get_legal_actions()
        board = g.get_global_state()[0]
        mem.push(g.step(rng.choice([a for a in actions if board[a[1]]] or actions)))
    v = mem.decision()
    e = Evidence(v.history)
    sampler = Sampler(e, [[1.0] * 12] * len(ORIGINS))
    for _ in range(4):
        guess = sampler.draw(rng)
        original = opening(v)
        for i, rank in guess.items():
            original[i] = -rank
        canonical = list(v.board)
        for cell, token in e.at.items():
            canonical[cell] = -guess[token]
        for move in v.actions:
            sim = Simulation(original, v.history)
            assert sim.decision() == v
            sim.move(move)
            value = coverage.one_ply(canonical, move, v.quiet)
            if sim.game.is_terminal():
                assert value == (1 + sim.game.get_rewards()[0]) / 2
            else:
                assert value == sim.game.get_global_state()[0] + [-1]


def test_four_common_samples_and_fixed_deep_budget(monkeypatch):
    torch.set_num_threads(1)
    actor = load_actor(BUNDLED["TACTIC-012"])
    initial = deal(Random(227), "dev", "screen", "screen")
    v = Memory(private_setup(initial, 0), 0, 0).decision()
    shallow, deep = [], []
    original, move = coverage.one_ply, Simulation.move

    def observe(board, action, quiet):
        shallow.append((tuple(board), action))
        return original(board, action, quiet)

    def record(sim, action):
        if not sim.prefix:
            deep.append((tuple(sim.game.get_global_state()[0]), action))
        move(sim, action)

    monkeypatch.setattr(coverage, "one_ply", observe)
    monkeypatch.setattr(Simulation, "move", record)
    pr = probabilities(actor, v)
    width = len(shallow) // 4
    assert width > 3 and len(deep) == 12
    for i in range(4):
        batch = shallow[i * width : (i + 1) * width]
        assert len({b for b, _ in batch}) == 1
        assert [a for _, a in batch] == [a for _, a in shallow[:width]]
        assert set(deep[i * 3 : i * 3 + 3]) <= set(batch)
    assert {a for a, p in zip(v.actions, pr) if p} == {a for _, a in deep}
    assert probabilities(actor, replace(v, actions=v.actions[::-1]))[::-1] == pytest.approx(pr)
