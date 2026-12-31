"""Public-prefix fixtures for decisions after taking a mine at the flag."""

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from junqi import challenge119
from junqi.envs.game import bucket, reconstruct, rotate
from junqi.search.tree import Simulation
from scripts import gate_race as race
from scripts.crossed_pairs import identity
from scripts.formation_rescue import rescue
from scripts.formation_twins121 import alternatives
from scripts.gate_positions import pairs

CASES = {
    n: ([0] * 30 + own, first, events, tuple(old))
    for n, first, own, events, old in json.loads(
        Path(__file__).with_name("gate_views.json").read_text()
    )
}
LOCAL = pytest.mark.skipif(
    not all((challenge119.ROOT / key).is_file() for key in challenge119.FILES),
    reason="optional 119 weights",
)


def view(n=0):
    own, f, events, _ = CASES[n]
    return reconstruct(own, 0, f, events)


def test_generated_half_isolation():
    rows = list(pairs(400, 64))
    assert rows == list(pairs(400, 64))
    seen = set()
    for block in rows:
        assert len(block) == 32
        for b in block:
            for half in (b[30:], [-x for x in b[:30][::-1]]):
                assert bucket(half) == 9 and identity(half) not in seen
                seen.add(identity(half))
    with pytest.raises(ValueError):
        list(pairs(400, 33))


def test_private_prefix_only_in_both_orientations():
    for n, (own, f, line, old) in CASES.items():
        assert not any(own[:30]) and min(own) >= 0
        flipped = reconstruct(
            own[::-1], 1, f ^ 1, [challenge119.reverse(e) for e in line]
        )
        v = view(n)
        assert flipped == v and old in v.actions
        assert rescue(v) and rescue(v) == rescue(flipped)
        assert all(r >= 0 or r in {-12, -13} for r in v.board)


def test_mask_and_root_move_checks():
    v = view()
    b = list(v.board)
    b[b.index(-13)] = -9
    with pytest.raises(ValueError, match="unmasked"):
        race.select(None, replace(v, board=tuple(b)), CASES[0][-1])
    with pytest.raises(ValueError, match="illegal"):
        race.select(None, v, (1, 1))


def test_minimum_is_per_world_and_plan():
    boards = [[0, -12, 0, 0], [0, 0, 0, -12]]
    regular = np.array([[0, 1], [0.5, 0.5]])
    fast = np.array([[1, 1], [1, 0]])
    panel = race.panel(boards, [regular, fast], False)
    assert panel == race.Panel((1, -0.5), (1, 1), False)
    assert panel.gain == 0.5


def test_one_bad_side_or_model_blocks_the_plan():
    good = race.Panel((2, 2), (3, 3), False)
    flags = {1, 3}
    assert race.accept([good, good], flags)
    assert not race.accept(None, flags)
    assert not race.accept([good], flags)
    assert not race.accept([good, replace(good, gains=(5, -3))], flags)
    assert not race.accept([good, replace(good, gains=(1, -1))], flags)
    assert not race.accept([good, replace(good, exposed=True)], flags)
    assert not race.accept([replace(good, gains=(0, 1))] * 2, flags)
    partial = replace(good, gains=(2, 0), counts=(3, 0))
    assert not race.accept([partial] * 2, flags)
    assert race.accept([partial] * 2, {1})


def test_preserve_existing_defence_and_noop(monkeypatch):
    monkeypatch.setattr(
        race, "compare", lambda *args: pytest.fail("unnecessary rollouts")
    )
    for n in (5881, 9585, 12192):
        assert race.select(None, view(n), CASES[n][-1]) is None


def test_retain_active_plan_and_recheck_after_reply(monkeypatch):
    own, first, line, old = CASES[0]
    expected = rescue(view())

    def proposal(*args):
        return expected

    monkeypatch.setattr(race, "select", proposal)
    keep = object()

    def base(own, side, first, events, pending):
        return rotate(old, side), pending

    player = race.Player(SimpleNamespace(actor=None, step=base))
    assert player.step(own, 0, first, line, keep) == (old, keep)
    for side in [0, 1]:
        setup = own[::-1] if side else own
        steps = line + [
            [0, 48, 53, 1, -1, -1],
            [1, 33, 34, 0, -1, -1],
            [0, 36, 42, 0, -1, -1],
            [1, 34, 54, 0, -1, -1],
        ]
        if side:
            steps = [challenge119.reverse(e) for e in steps]
        pending = None
        for i, move in enumerate([(48, 53), (36, 42), (42, 48)]):
            action, pending = player.step(
                setup, side, first ^ side, steps[: 37 + 2 * i], pending
            )
            assert action == rotate(move, side)
        assert pending is None


def test_same_observation_for_different_attackers():
    v = view()
    worlds = list(alternatives(v, 12204, 2))
    assert [r for r, _ in worlds] == [4, 4, 9, 9]
    assert len({tuple(b) for _, b in worlds}) == 4
    for _, b in worlds:
        u = Simulation(b, v.history).decision()
        assert u == v
        assert race.action(u, list(range(len(u.actions))), True) == race.action(
            v, list(range(len(v.actions))), True
        )


@LOCAL
def test_full_policy_reproduces_masked_decisions():
    torch.set_num_threads(1)
    base = challenge119.load()[1].player
    player = race.Player(base)
    changed = set()
    for n, (own, f, line, old) in CASES.items():
        assert base.step(own, 0, f, line, None) == (old, None)
        move, pending = player.step(own, 0, f, line, None)
        if move != old:
            changed.add(n)
            assert (move, pending) == rescue(view(n))
        else:
            assert pending is None
    assert changed == {0, 3188, 4837, 6453, 9589}
    own, f, line, _ = CASES[0]
    m, state = player.step(own[::-1], 1, f ^ 1, [challenge119.reverse(e) for e in line])
    assert (rotate(m, 1), state) == rescue(view())


def test_replay_checks_events_scores_and_rotation(monkeypatch):
    from copy import deepcopy

    from junqi._engine import Game

    from scripts import gate_trial

    board = next(pairs(122, 32))[0]
    game = Game(board, 0)
    line = []
    while not game.is_terminal():
        line.append(game.step(game.get_legal_actions()[0]))
    score = (game.get_rewards()[0] + 1) / 2
    label = {"score": score, "events": line}
    row = {"games": [label, deepcopy(label)], "board": board, "first": 0, "k": 2}
    assert gate_trial.prefix(row) == line[:2]
    bad = deepcopy(row)
    bad["games"][0]["score"] = -1
    with pytest.raises(ValueError, match="terminal mismatch"):
        gate_trial.prefix(bad)
    bad = deepcopy(row)
    bad["games"][0]["events"][0][3] = 99
    with pytest.raises(ValueError, match="prefix"):
        gate_trial.prefix(bad)
    bad = deepcopy(row)
    bad["games"][1]["events"][-1][3] = 99
    with pytest.raises(ValueError, match="event mismatch"):
        gate_trial.prefix(bad)
    monkeypatch.setattr(
        gate_trial, "play", lambda p, b, f, seat, prefix: (line, score + seat)
    )
    with pytest.raises(ValueError, match="rotation"):
        gate_trial.verify(row, False, None)


def test_simulated_opponent_recovers_only_their_private_view():
    from junqi.envs.game import Memory, private_setup
    from junqi.search.evidence import Evidence
    from junqi.search.guard import Guard

    v = view()
    b = next(alternatives(v, 12204, 1))[1]
    u = Simulation(b, v.history)
    old = CASES[0][-1]
    u.move(old)
    opponent = u.decision()
    m = Memory(private_setup(b, 1), 1, 1)
    for e in CASES[0][2]:
        m.push(e)
    m.push((0, *old, 1, -1, -1))
    assert opponent == m.decision()
    assert all(x >= 0 or x in {-12, -13} for x in opponent.board)
    g = Guard(opponent, Evidence(opponent.history))
    assert race.rush(opponent) <= g.legal
    assert race.action(opponent, list(range(len(opponent.actions))), True) in g.legal


def test_summary_never_picks_a_branch_for_each_hidden_army(monkeypatch):
    from scripts import gate_trial

    v = view()
    a = {"score": 1.0}
    b = {"score": 0.0}
    rows = [
        {"board": board, "first": 1, "games": games}
        for (_, board), games in zip(
            alternatives(v, 12204, 1), ([a, b, a], [b, a, b]), strict=True
        )
    ]
    # Isolate scoring from engine replay, which is checked separately above.
    monkeypatch.setattr(gate_trial, "prefix", lambda row: CASES[0][2])
    assert gate_trial.summarize(rows) == {
        "views": 1,
        "points": [1.0, 1.0, 1.0],
        "best_fixed_per_view": 1.0,
    }
    rows[1]["games"][-1] = a
    with pytest.raises(ValueError, match="one observation"):
        gate_trial.summarize(rows)
