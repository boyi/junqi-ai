"""Protect certifiable defences while filtering known non-flag headquarters."""

import json
from dataclasses import replace
from pathlib import Path
from random import Random

import pytest
import torch

from junqi.envs.game import BASES
from junqi.models.policy import load_actor
from junqi.search import headquarters as hq
from junqi.search.rescue import Defence
from junqi.search.tree import Search
from scripts.safe_replay import invariant
from scripts.sampling_replay import observe
from scripts.teach_probe import best

ROOT = Path(__file__).parents[1]
CASES = json.loads(Path(__file__).with_name("headquarters_cases.json").read_text())


@pytest.mark.parametrize("name", ["commander", "captain", "empty"])
def test_mobile_replacement_respects_existing_certificates(name):
    row = CASES[name]
    v = observe(row["view"])
    first, other = tuple(row["old"]), tuple(row["new"])
    proof = Defence(v)
    assert first[1] in (1, 3) and 12 not in proof.guard.known.get(first[1], ())
    if name == "empty":
        assert v.board[first[1]] == 0
    pool = hq.candidates(v, first, proof)
    assert len(pool) == row["n"] and other in pool
    assert not any(j in BASES for _, j in pool)
    for depth in (1, 2, 3):
        if proof.check([first], depth, True):
            assert proof.check(sorted(pool), depth, True) == pool
        else:
            assert not proof.check(sorted(pool), depth, False)
    score = [float(m == first) for m in v.actions]
    prior = [float(m == other) for m in v.actions]
    assert best(v, hq.reconsider(v, score, prior)) == other
    assert best(v, score) == first
    tied = [1.0] * len(score)
    assert hq.reconsider(v, tied, prior) is tied


def test_no_override_if_flag_possible_or_forced_or_blocking_a_loss(monkeypatch):
    row = CASES["commander"]
    v = observe(row["view"])
    first = tuple(row["old"])
    j = first[1]
    proof = Defence(v)
    proof.guard.known[j] = {3, 12}
    assert not hq.candidates(v, first, proof)
    proof = Defence(v)
    board = list(v.board)
    board[j] = -12
    assert not hq.candidates(replace(v, board=tuple(board)), first, proof)
    assert not hq.candidates(replace(v, quiet=68), first, proof)
    proof.guard.forced = {first}
    assert not hq.candidates(v, first, proof)
    proof.guard.forced = set()
    proof.guard.danger = {j}
    assert not hq.candidates(v, first, proof)
    proof = Defence(v)
    with monkeypatch.context() as patch:
        patch.setattr(hq, "prove", lambda *_: (3, [first]))
        assert not hq.candidates(v, first, proof)
    with monkeypatch.context() as patch:
        patch.setattr(hq, "terminal_moves", lambda *_: ({first}, set(), set()))
        assert not hq.candidates(v, first, proof)
    monkeypatch.setattr(
        proof,
        "check",
        lambda moves, depth, hold: {first} & set(moves) if hold else set(),
    )
    assert not hq.candidates(v, first, proof)


def test_mobile_checkpoint_requires_053():
    payload = torch.load(
        ROOT / "junqi/web/tactic010.pt", map_location="cpu", weights_only=True
    )
    for value in (True, 1, None):
        with pytest.raises(ValueError, match="requires 053"):
            Search(dict(payload, keep_mobile054=value))


def test_confirmation_and_rear_search_are_separate_controls():
    paths = [ROOT / "experiments" / p for p in ("053.pt", "054H.pt")]
    if not all(p.exists() for p in paths):
        pytest.skip("optional headquarters weights")
    torch.set_num_threads(1)
    for model, key in zip(map(load_actor, paths), ("old", "new"), strict=True):
        assert model.search.keep_mobile == (key == "new")
        assert not model.search.conditional_rear
        for row in CASES.values():
            v = observe(row["view"])
            assert best(v, invariant(model, v, Random(79324))) == tuple(row[key])
