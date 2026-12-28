"""Referee checks for local exchange estimates and masked 035 regressions."""

import json
from random import Random
from types import SimpleNamespace

import numpy as np
import pytest
from junqi._engine import Game

from junqi.envs.game import BASES, deal, reconstruct
from junqi.models.policy import load_actor
from junqi.search.evidence import Evidence
from junqi.search.exchange import adjust, exchange, recovery, trade, values
from junqi.search.guard import Guard
from junqi.search.safety import choices
from junqi.web.service import OPTIONAL
from scripts.build_verified import build
from scripts.check_draws import choose
from scripts.fit_exchange import fit, rows, train
from scripts.safe_replay import invariant

FIT = OPTIONAL["TACTIC-035"].with_name("exchange037.json")
COST = values(json.loads(FIT.read_text())["material"])


def make(items):
    b = [0] * 60
    for i, r in items.items():
        b[i] = r
    return b


def referee(board, line):
    g = Game.position(board, 0)
    for action in line:
        g.step(action)
    return g


def balance(board):
    return sum(
        COST[abs(r)] * (1 if r > 0 else -1)
        for i, r in enumerate(board)
        if i not in BASES
    )


def test_single_world_exchange_matches_independent_referee():
    rng = Random(537)
    # Each army keeps a spare mover, so the local exchange cannot end play.
    for _ in range(140):
        b = make(
            {
                1: -12,
                58: 12,
                4: -3,
                55: 2,
                30: rng.randint(1, 10),
                25: -rng.randint(0, 10),
                20: -rng.randint(1, 10),
                26: -rng.randint(1, 10),
                32: rng.randint(1, 10),
                5: -rng.randint(1, 10),
                29: rng.randint(1, 10),
            }
        )
        g = SimpleNamespace(
            known={i: {-r} for i, r in enumerate(b) if r < 0}, possible=b
        )
        move = (30, 25)
        first = referee(b, [move])
        possible = [balance(first.get_global_state()[0])]
        for reply in first.get_legal_actions():
            if reply[1] != 25:
                continue
            second = referee(b, [move, reply])
            options = [balance(second.get_global_state()[0])]
            for m in second.get_legal_actions():
                if m[1] == 25:
                    options.append(
                        balance(referee(b, [move, reply, m]).get_global_state()[0])
                    )
            possible.append(max(options))
        assert exchange(b, g, [b], move, COST) == pytest.approx(
            min(possible) - balance(b)
        )


def test_same_observation_does_not_pick_a_different_piece_per_hidden_world():
    # The unknown counterattacker arriving from 20 might be 5 or 8.
    # A brigade at 30 beats only 5. The bomb at 26 trades with either.
    board = make({20: -5, 25: 2, 30: 6, 26: 10})
    assert recovery(board, 20, 25, [5, 8], COST) == pytest.approx(
        [COST[5] - COST[10], COST[8] - COST[10]]
    )
    assert trade(1, 11, COST) == COST[11]
    assert trade(9, 11, COST) == -COST[9]


def test_only_engineer_can_turn_to_detonate_a_bomb():
    worlds = [make({30: 10, 7: -r, 1: -12, 58: 12, 4: -3}) for r in (1, 2)]
    # A small synthetic price for engineers makes a detonation profitable.
    costs = (0.0, 0.1, *COST[2:])
    guard = SimpleNamespace(possible=worlds[0], known={7: {1, 2}, 1: {12}, 4: {3}})
    assert exchange(worlds[0], guard, worlds, (30, 25), costs) == pytest.approx(
        (0.1 - COST[10]) / 2
    )
    assert exchange(worlds[0], guard, worlds, (30, 36), costs) == 0


def test_early_retreat_frozen_observation_and_colour_swap(tmp_path):
    # 035 vs 016, batch 000, game 27, ply 2. Nothing from the suffix or enemy setup.
    half = [
        2,
        5,
        6,
        6,
        9,
        3,
        0,
        3,
        0,
        1,
        2,
        8,
        0,
        3,
        10,
        10,
        0,
        7,
        0,
        1,
        11,
        2,
        4,
        4,
        1,
        5,
        12,
        11,
        11,
        7,
    ]
    v = reconstruct(half[::-1] + [0] * 30, 1, 0, [[0, 37, 36, 0, -1, -1]])
    assert reconstruct([0] * 30 + half, 0, 1, [[1, 22, 23, 0, -1, -1]]) == v
    guard = Guard(v, Evidence(v.history))
    old, new = (34, 29), (34, 38)
    assert {old, new} <= choices(v, guard=guard)
    if OPTIONAL["TACTIC-016"].exists():
        path = tmp_path / "new.pt"
        build(OPTIONAL["TACTIC-016"], path, material=FIT)
        actor = load_actor(path)
        assert choose(actor, v) == new
        actor.search.material = None
        assert choose(actor, v) == old
    else:
        actor = load_actor(FIT.with_name("coverage.json"))
        actor.search.verify = True
        actor.search.strength = 3.0
    actor.search.material = COST
    dist = invariant(actor, v, Random(617))
    assert sum(dist) == pytest.approx(1.0)
    evidence = Evidence(v.history)
    pred = actor.search.distribution(evidence, v.history).tolist()
    ranked = {old: 1.0, new: 1.0}
    adjust(ranked, COST, 3.0, v, evidence, pred, guard)
    assert 0 < ranked[old] < ranked[new] == 1.0


@pytest.mark.parametrize("reason", ["danger", "forced", "deadline", "endgame"])
def test_preserve_forced_play_and_deadline(reason):
    guard = SimpleNamespace(
        danger=reason == "danger", forced=reason == "forced", possible=[-2] * 60
    )
    v = SimpleNamespace(
        quiet=69 if reason == "deadline" else 0,
        board=[0] * 59 + [2] if reason == "endgame" else [2] * 60,
    )
    ranked = {(30, 25): 1.0}
    adjust(ranked, COST, 3.0, v, None, None, guard)
    assert ranked == {(30, 25): 1.0}


def test_fit_rejects_test_boards_and_overlap(tmp_path):
    rng = Random(324)
    path = tmp_path / "test.jsonl"
    path.write_text(json.dumps({"initial": deal(rng, "test")}))
    with pytest.raises(ValueError, match="training split"):
        rows([path])
    from junqi.envs.game import BOARD, RULES

    board = deal(rng, "train")
    g = Game(board, 0)
    events = []
    while not g.is_terminal():
        events.append(g.step(rng.choice(g.get_legal_actions())))
    path.write_text(
        json.dumps(
            {
                "rules": RULES,
                "board": BOARD,
                "initial": board,
                "first": 0,
                "events": events,
                "result": g.result(),
            }
        )
    )
    x, y, _, _ = rows([path])
    assert len(x) == (len(events) - 1) // 8
    for t, row in enumerate(x, 1):
        prefix = Game(board, 0)
        for e in events[: 8 * t]:
            prefix.step(tuple(e[1:3]))
        state = prefix.get_global_state()[0]
        assert row[1:] @ np.array(COST[1:]) == pytest.approx(balance(state))
    assert np.allclose(fit(x, y), fit(-x, 1 - y))
    with pytest.raises(ValueError, match="overlapping"):
        train([path], path)


@pytest.mark.parametrize("invalid", [[], [1.0] * 10 + [float("nan")], [0.0] * 11])
def test_bad_material(invalid):
    with pytest.raises(ValueError):
        values(invalid)


def test_exchange_search_keeps_a_proven_escape(tmp_path):
    from pathlib import Path

    from junqi.search.rescue import Defence

    # Website formations, batch 009, game 11. Only the visible prefix.
    case = json.loads(Path(__file__).with_name("exchange_defence.json").read_text())
    events = case["events"]
    v = reconstruct([0] * 30 + case["own"], 0, events[0][0], events)
    proof = Defence(v)
    before, after = (13, 7), (46, 52)
    assert proof.check([before], 2, False) == {before}
    assert proof.check([after], 2, True) == {after}
    if OPTIONAL["TACTIC-016"].exists():
        out = tmp_path / "combined.pt"
        build(OPTIONAL["TACTIC-016"], out, material=FIT, committed=True)
        actor = load_actor(out)
        assert actor.search.baseline_move(actor, v) == before
        assert choose(actor, v) == after
        invariant(actor, v, Random(6337))
