"""Reproduce tactical decisions with the same public data available to each player."""

from dataclasses import replace
from pathlib import Path
from random import Random

import pytest
import torch

from junqi._engine import Game, formation
from junqi.agents.inference import probabilities
from junqi.audit_tactics import inspect
from junqi.benchmark.opening import benchmark
from junqi.envs.game import View, bucket, deal, private_setup, reconstruct, rotate
from junqi.models.belief import possibilities
from junqi.models.informed import assess, exchange
from junqi.models.policy import networks
from junqi.training.games import Table, play
from junqi.training.storage import records
from junqi.web.service import Match


ROOT = Path(__file__).resolve().parents[1]
CASES = list(records(ROOT / "examples/TACTIC-003-cases/replay.jsonl"))


def decision(game, step, side):
    rec = CASES[game - 1]
    return reconstruct(
        private_setup(rec["initial"], side), side, rec["first"], rec["events"][: step - 1]
    )


def allowed(v):
    _, mask = assess(v)
    return {a for a, ok in zip(v.actions, mask, strict=True) if ok}


@pytest.mark.parametrize(
    "game,step,side,move",
    [
        (1, 38, 0, (6, 1)),
        (2, 32, 0, (50, 51)),
        (3, 35, 0, (15, 51)),
        (5, 34, 1, (53, 58)),
    ],
)
def test_certain_win_or_defence(game, step, side, move):
    v = decision(game, step, side)
    assert allowed(v) == {rotate(move, side)}
    actual = rotate(CASES[game - 1]["events"][step - 1][1:3], side)
    mistake = "missed_deduced" if game in (1, 5) else "missed_defence"
    assert inspect(v, actual)[mistake] == 1
    assert inspect(v, rotate(move, side))[mistake] == 0

    # Reflect public evidence and the private board horizontally.
    def flip(i):
        return i + 4 - 2 * (i % 5) if i >= 0 else i

    mirror = View(
        tuple(v.board[flip(i)] for i in range(60)),
        tuple(v.moved[flip(i)] for i in range(60)),
        v.quiet,
        tuple((flip(i), flip(j)) for i, j in v.actions),
        tuple(
            (p, flip(i), flip(j), outcome, rank, flip(a), flip(b))
            for p, i, j, outcome, rank, a, b in v.history
        ),
    )
    assert allowed(mirror) == {tuple(map(flip, rotate(move, side)))}


def test_evidence_older_than_twelve_plies_and_only_bad_move():
    v = decision(4, 35, 0)
    assert possibilities(v.history)[6] == [11]
    assert (5, 6) not in allowed(v)
    assert inspect(v, (5, 6))["avoidable_loss_of_piece"] == 1
    assert (5, 6) in allowed(replace(v, actions=((5, 6),)))
    assert exchange(1, (11,)) == (1, 1)
    assert exchange(10, (11,)) == (1, 0)
    assert exchange(9, (11,)) == (0, 0)


def test_two_threats_and_no_certain_save():
    b = [0] * 60
    b[56], b[51], b[55], b[50], b[6], b[1], b[3] = 12, -13, -13, 10, 2, -13, -13
    hist = ((1, 25, 51, 0, 0, -1, -1), (1, 26, 55, 0, 0, -1, -1))
    v = View(tuple(b), (False,) * 60, 0, ((50, 51), (6, 1), (6, 5)), hist)
    assert allowed(v) == {(6, 1)}
    assert allowed(replace(v, quiet=69)) == {(6, 5)}
    no_rescue = replace(v, actions=((50, 51), (6, 5)))
    assert allowed(no_rescue)


def test_single_commander_and_disclosed_flag():
    history = ((1, 25, 30, 1, 8, -1, -1),)
    known = possibilities(history)
    assert known[30] == [9]
    assert all(9 not in ranks for cell, ranks in known.items() if cell != 30)
    after = possibilities(history + ((0, 31, 30, 3, 10, -1, 1),))
    assert after[1] == [12] and 12 not in after[3]
    assert all(9 not in ranks for ranks in after.values())
    assert 12 not in possibilities(((0, 6, 1, 4, 1, -1, -1),))[3]


def test_long_cycle_and_forced_fallback():
    b = [0] * 60
    b[26], b[56], b[1], b[3] = 4, 12, -13, -13
    # A round trip longer than the old eight-ply window.
    history = []
    cycle = [(26, 27), (27, 28), (28, 29), (29, 24), (24, 29), (29, 26)]
    for k, (i, j) in enumerate(cycle * 2):
        a, z = (15, 21) if k % 2 == 0 else (21, 15)
        history.extend([(0, i, j, 0, 4, -1, -1), (1, a, z, 0, 0, -1, -1)])
    v = View(tuple(b), (False,) * 60, 24, ((26, 27), (26, 25)), tuple(history))
    assert allowed(v) == {(26, 25)}
    assert allowed(replace(v, actions=((26, 27),))) == {(26, 27)}


def assert_layout(half):
    flag = half.index(12)
    assert all(half[i] == 11 for i in (flag - 5, flag - 1, flag + 1))
    assert sorted(half[:5]) in ([1, 1, 6, 8, 9], [1, 1, 7, 8, 9])
    assert 10 in (half[5], half[10]) and 10 in (half[9], half[14])


def test_layout_variety_and_split_after_rearrangement():
    rng = Random(123)
    lines = set()
    for _ in range(100):
        board = deal(rng, "test", "advanced", "fortress")
        Game(board)
        red, black = board[30:], [-x for x in board[:30][::-1]]
        assert bucket(red) == bucket(black) == 9
        assert_layout(red)
        lines.add(tuple(red[:5]))
        flag = black.index(12)
        assert all(black[i] == 11 for i in (flag - 5, flag - 1, flag + 1))
    assert len(lines) > 10


@pytest.mark.parametrize("side", [0, 1])
def test_automated_layout_uses_only_the_computer_half(side, monkeypatch):
    monkeypatch.setattr("junqi.web.service.SystemRandom", lambda: Random(42))
    match = Match(side, 0, "TACTIC-004")
    computer = match.initial[30:] if side else [-x for x in match.initial[:30][::-1]]
    assert_screen(computer)
    before = computer.copy()
    a, b = (25, 26) if side else (30, 31)
    state = match.update(dict(op="swap", action=[a, b]), {})
    assert state["cells"].count(-13) == 25
    assert before == (match.initial[30:] if side else [-x for x in match.initial[:30][::-1]])


def assert_screen(half):
    flag = half.index(12)
    assert all(half[i] == 11 for i in (flag - 5, flag - 1, flag + 1))
    assert half[54 - flag] not in (1, 8, 9)
    assert 2 <= half[0] <= 5 and 2 <= half[4] <= 5
    assert half[1] == half[3] == 1
    assert sum(half[i] == 10 for i in (5, 7, 9)) == 2


def test_screen_and_bomb_traps_are_legal_and_reproducible():
    rng = Random(19)
    positions = set()
    for trap in ("flank", "center"):
        for _ in range(100):
            board = deal(rng, "test", "screen", trap)
            Game(board)
            red, black = board[30:], [-x for x in board[:30][::-1]]
            assert bucket(red) == bucket(black) == 9
            assert_screen(red)
            positions.add(tuple(i for i, rank in enumerate(red) if rank == 10))
            assert black[:5] == [2, 1, 9 if trap == "flank" else 2, 1, 2]
            assert black[5 if trap == "flank" else 7] == black[9] == 10
    assert positions == {(5, 7), (5, 9), (7, 9)}


def test_paired_layout_benchmark():
    model = ROOT / "junqi/web/tactical.pt"
    result = benchmark(model, "screen", "flank", games=4)
    counts = result["outcomes"]
    assert counts["win"] + counts["draw"] + counts["loss"] == 4
    assert result["score"] == (counts["win"] + counts["draw"] / 2) / 4
    with pytest.raises(ValueError):
        benchmark(model, "screen", "center", games=3)


def test_estimates_agree_with_every_referee_matchup():
    for rank in range(1, 11):
        for enemy in range(1, 13):
            b = [0] * 60
            b[6], b[1] = rank, -enemy
            outcome = Game.position(b, 0).step((6, 1))[3]
            assert exchange(rank, (enemy,)) == (outcome != 2, outcome in (1, 4))


def test_batched_matches_agree_with_full_public_reconstruction():
    torch.set_num_threads(1)
    actor, _ = networks("informed")
    tables = [Table(i, formation(i, i + 21), i % 2, ("a", "a")) for i in range(4)]
    play(tables, {"a": actor}, Random(11))
    for t in tables:
        for k, event in enumerate(t.events):
            p = event[0]
            v = reconstruct(private_setup(t.initial, p), p, t.first, t.events[:k])
            probs = probabilities(actor, v)
            assert sum(probs) == pytest.approx(1)
            assert probs[v.actions.index(rotate(event[1:3], p))] == pytest.approx(max(probs))
