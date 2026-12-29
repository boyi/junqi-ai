"""Last-piece certificates use only the player's own opening and public events."""

import json
from dataclasses import replace
from pathlib import Path
from random import Random

import pytest
import torch
from junqi._engine import moves

from junqi.models.policy import load_actor
from junqi.search.blockade import Outlook, analyze, reconsider, replacements
from junqi.search.endgame import mobile
from junqi.search.evidence import turns
from junqi.search.rescue import Defence
from junqi.search.tree import Search, Simulation
from scripts.last_exit_audit import examine
from scripts.last_exit_pairs import initialize
from scripts.safe_replay import alternate, invariant
from scripts.sampling_replay import observe
from scripts.teach_probe import best

ROOT = Path(__file__).parents[1]
CASES = json.loads(Path(__file__).with_name("last_exit_cases.json").read_text())
PROPOSALS = {
    "bend": (False, False, False),
    "trapped": (False, True, False),
    "escape": (False, True, False),
    "crossfire": (False, True, True),
    "conditional": (False, True, True),
    "objective": (True, True, False),
}


def position(name):
    row = CASES[name]
    return observe(row["view"]), tuple(row["proposal"])


@pytest.mark.parametrize("name", PROPOSALS)
def test_public_case_matches_referee_and_equivalent_armies(name):
    v, move = position(name)
    expected = Outlook(*PROPOSALS[name])
    assert analyze(v, move) == expected
    report = examine(v, move)
    assert report["checked"] >= 1
    witness = report["witness"]
    assert bool(witness) == expected.can_lose
    if witness:
        game = Simulation(witness["initial"], v.history).game
        game.step(move)
        game.step(witness["reply"])
        assert game.result() == (1, "blocked")
    other = list(alternate(v, Random(5705)))[:2]
    assert len({tuple(b) for b, _ in other}) == 2
    for _, same in other:
        assert same == v
        assert analyze(same, move) == expected


def test_same_engineer_must_make_the_turn_and_fight():
    v, move = position("bend")
    proof = Defence(v)
    assert not proof.check([move], 1, True)
    board = proof.guard.possible.copy()
    i, j = move
    board[i], board[j] = 0, board[i]
    occupied = {k for k, rank in enumerate(board) if rank}
    attackers = [x for x, y in moves(board, 1) if y == j]
    assert attackers == [9, 29] and board[j] == 6
    assert all(turns(x, j, occupied) for x in attackers)
    assert not replacements(v, move, "exact")
    assert replacements(v, move, "cautious")


def test_one_reply_must_exist_but_its_source_need_not_be_fixed():
    v, move = position("crossfire")
    proof = Defence(v)
    assert not proof.check([move], 1, False)
    assert analyze(v, move).always_exposed
    assert replacements(v, move, "exact") == {(6, 11)}
    assert not analyze(v, (6, 11)).can_lose
    assert all(1 in proof.guard.known[x] for x in (5, 13))


@pytest.mark.parametrize("name", ["trapped", "escape", "crossfire"])
def test_safe_replacements_preserve_defensive_certificates(name):
    view, first = position(name)
    if name == "trapped":
        assert mobile(view.board, 0) == 2
        assert {i for i, _ in view.actions} == {first[0]}
    d = Defence(view)
    pool = replacements(view, first, "exact")
    assert pool and d.check(sorted(pool), 1, True) == pool
    assert all(not analyze(view, m).can_lose for m in pool)
    for depth in (2, 3):
        assert not d.check(sorted(pool), depth, False)
    scores = [float(m == first) for m in view.actions]
    prior = [1.0] * len(scores)
    assert best(view, reconsider(view, scores, prior, "exact")) in pool
    assert reconsider(view, prior, prior, "exact") is prior


def test_preserve_flag_probe_draw_and_no_certifiable_escape():
    v, move = position("objective")
    assert analyze(v, move).can_win
    assert not replacements(v, move, "exact")
    v, move = position("conditional")
    d = Defence(v)
    assert analyze(v, move).always_exposed
    held = d.check(v.actions, 1, True)
    assert held and d.check(sorted(held), 2, False) == held
    assert not replacements(v, move, "exact")
    v, move = position("crossfire")
    assert not analyze(replace(v, quiet=69), move).can_lose
    with pytest.raises(ValueError, match="legal"):
        analyze(v, (6, 6))


def test_last_exit_requires_unmodified_control():
    state = torch.load(
        ROOT / "junqi/web/tactic010.pt", map_location="cpu", weights_only=True
    )
    for invalid in (True, None, "exact", "typo"):
        with pytest.raises(ValueError, match="requires the 054H"):
            Search(dict(state, last_exit057=invalid))


def test_swaps_check_payload_and_reproduce_changed_moves():
    paths = [ROOT / "experiments" / p for p in ("054H.pt", "057.pt", "057P.pt")]
    if not all(p.exists() for p in paths):
        pytest.skip("optional last-exit checkpoints")
    initialize(*paths)
    with pytest.raises(ValueError, match="model differs"):
        initialize(paths[0], paths[2], paths[1])
    players = [load_actor(p) for p in paths]
    for name, moves_by_model in (
        ("crossfire", [(6, 7), (6, 11), (6, 11)]),
        ("trapped", [(46, 45), (46, 47), (46, 47)]),
        ("bend", [(52, 50), (52, 50), (52, 46)]),
    ):
        v, _ = position(name)
        for actor, expected in zip(players, moves_by_model, strict=True):
            assert best(v, invariant(actor, v, Random(574))) == expected


def test_universal_gate_preserves_optional_gambles():
    view, move = position("crossfire")
    assert replacements(view, move, "forced") == {(6, 11)}
    view, move = position("trapped")
    assert replacements(view, move, "exact")
    assert not replacements(view, move, "forced")
    path = ROOT / "experiments" / "057C.pt"
    if path.exists():
        torch.set_num_threads(1)
        player = load_actor(path)
        for name, expected in (("crossfire", (6, 11)), ("trapped", (46, 45))):
            v, _ = position(name)
            assert best(v, invariant(player, v, Random(575))) == expected
