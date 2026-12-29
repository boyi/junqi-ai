import json
from pathlib import Path
from random import Random
from types import SimpleNamespace

import pytest
import torch

from junqi.envs.game import reconstruct
from junqi.models.policy import load_actor
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard
from junqi.search.retreat import exposed, reconsider
from junqi.search.tree import Search
from scripts.afterstate_pairs import load
from scripts.safe_replay import invariant
from scripts.teach_probe import best


def test_rail_turn_and_capture_require_same_rank():
    board = [0] * 60
    board[5], board[28] = -1, 2
    g = SimpleNamespace(possible=board, known={5: {1, 9}})
    # Engineer can turn but cannot eat. Commander can eat but cannot turn.
    assert not exposed(g, (28, 29), 28)
    assert board[5] == -1 and board[28] == 2
    board[5], board[25] = 0, -9
    g.known = {25: {9}}
    assert exposed(g, (28, 29), 28)
    board[25], board[10] = 0, -9
    g.known = {10: {9}}
    board[6] = 3
    assert not exposed(g, (28, 29), 6)
    assert not exposed(g, (6, 11), 6)  # Camp protects its occupant.


def view():
    row = json.loads(Path(__file__).with_name("retreat_case.json").read_text())
    assert set(row) == {"own", "first", "events"}
    return reconstruct([0] * 30 + row["own"], 0, row["first"], row["events"])


def test_turning_down_attack_must_not_drop_engineer():
    v = view()
    attack, quiet = (14, 8), (14, 9)
    assert v.board[14] == 1 and v.quiet == 12
    g = Guard(v, Evidence(v.history))
    assert exposed(g, quiet, attack[0])
    original = [float(m == attack) for m in v.actions]
    proposal = [float(m == quiet) for m in v.actions]
    assert reconsider(v, original, proposal) is original
    assert reconsider(v, proposal, original) is original
    assert reconsider(v, original, original) is original


def test_changed_decision_invariant_under_hidden_armies():
    root = Path(__file__).parents[1] / "experiments"
    if not (root / "080P.pt").exists():
        pytest.skip("requires frozen 080P")
    torch.set_num_threads(1)
    for value in (1, False, "true"):
        with pytest.raises(ValueError, match="retreat protection"):
            Search(dict(load(root / "080S.pt"), protect_retreat080=value))
    with pytest.raises(ValueError, match="retreat protection"):
        Search(dict(load(root / "080.pt"), protect_retreat080=True))
    v = view()
    for k, j in [("061", 8), ("080", 9), ("080S", 9), ("080P", 8)]:
        model = load_actor(root / (k + ".pt"))
        assert best(v, invariant(model, v, Random(81304))) == (14, j)
