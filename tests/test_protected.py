"""The three synthetic fixtures include only our setup and public events."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from junqi.envs.game import reconstruct, rotate
from junqi.search.conversion import Estimate, forecasts, pick
from junqi.search.protected import ProtectedPlayer, capture_safe, select
from junqi.search.sampling import opening
from scripts.capture_check import challenge
from scripts.check_draws import choose
from scripts.convert_audit import audit
from scripts.convert_trial import change

BASE = Path(__file__).parents[1] / "experiments" / "061.pt"


def case(name):
    path = Path(__file__).with_name("protected_cases.json")
    row = json.loads(path.read_text())[name]
    events = row["events"]
    v = reconstruct([0] * 30 + row["own"], 0, events[0][0], events)
    return v, tuple(row["old"]), tuple(row["attack"]), events


@pytest.mark.parametrize(
    ("name", "targets", "pairs", "lost", "retaken"),
    [("risk", 8, 185, 1, 0), ("reply", 9, 236, 0, 13), ("safe", 1, 29, 0, 0)],
)
def test_full_assignment_and_engine_agree(name, targets, pairs, lost, retaken):
    v, _, a, _ = case(name)
    c = challenge(v, a)
    assert c["targets"] == targets and c["pairs"] == pairs
    assert c["loss"] == lost
    if not lost:
        assert c["retake"] == retaken
    assert capture_safe(v, a) == (not lost and not retaken)


def test_reject_hidden_input_and_unrelated_moves():
    v, old, a, _ = case("risk")
    b = list(v.board)
    b[a[1]] = -7
    for f in (capture_safe, challenge):
        with pytest.raises(ValueError, match="unmasked"):
            f(replace(v, board=tuple(b)), a)
        with pytest.raises(ValueError):
            f(v, old)


def test_press_requires_both_batches_and_keeps_immediate_win():
    old = (11, 5)
    a = Estimate((7, 9), 0, 0, 0.625, 0.75)
    assert select(old, [(a, a)]) == old
    assert select(old, [(a, a)], press=True) == a.move
    for b in (
        a._replace(old_score=0.75),
        a._replace(old_score=0.6875),
        a._replace(old_score=0.25, new_score=0.625),
    ):
        assert select(old, [(a, b)], press=True) == old
    c = Estimate((8, 9), 15, 0, 1, 1)
    assert select(old, [(a, a), (c, c)], press=True) == c.move
    with pytest.raises(ValueError, match="contradicts"):
        select(old, [(c, c._replace(failed=1))])


def test_bad_mode_and_truncated_archive(tmp_path):
    with pytest.raises(ValueError, match="unknown"):
        change(None, None, None, "unguarded")
    path = tmp_path / "bad.jsonl"
    path.write_text('{"key":[1]}\n')
    with pytest.raises(ValueError):
        audit([], path, guarded=True)


@pytest.mark.skipif(not BASE.is_file(), reason="requires frozen 061")
@pytest.mark.parametrize("name", ["risk", "reply", "safe"])
def test_real_policy_keeps_only_protected_091_move(name):
    torch.set_num_threads(1)
    v, old, m, events = case(name)
    first = events[0][0]
    player = ProtectedPlayer(BASE)
    assert choose(player.actor, v) == old
    assert pick(old, forecasts(player.actor, v, old)) == m
    expected = m if name == "safe" else old
    assert player.choose(opening(v), 0, first, events) == expected
    other = [
        [
            1 - p,
            *rotate((i, j), 1),
            k,
            59 - y if y >= 0 else -1,
            59 - x if x >= 0 else -1,
        ]
        for p, i, j, k, x, y in events
    ]
    assert player.choose(opening(v)[::-1], 1, 1 - first, other) == rotate(expected, 1)
    assert (
        ProtectedPlayer(BASE, press=True).choose(opening(v), 0, first, events)
        == expected
    )


def test_offline_labels_keep_masked_pairs_together(monkeypatch):
    from scripts import convert_teacher

    v, old, new, _ = case("safe")
    actor = object()
    calls = []

    def rollout(board, view, move, model, opponent):
        assert model is opponent is actor and view is v
        calls.append((board, move))
        return {"score": float(move == new)}

    def rows(count):
        return [(i, (old, new), [0.5, 0.5]) for i in range(count)]

    monkeypatch.setattr(convert_teacher, "finish", rollout)
    monkeypatch.setattr(convert_teacher, "samples", lambda *_: rows(32))
    result = convert_teacher.label(actor, v)
    assert result == {
        "moves": (old, new),
        "pairs": [{"quick": [0.5, 0.5], "full": [0, 1]}] * 32,
    }
    assert calls == [(i, m) for i in range(32) for m in (old, new)]
    monkeypatch.setattr(convert_teacher, "samples", lambda *_: rows(31))
    with pytest.raises(ValueError, match="incomplete"):
        convert_teacher.label(actor, v)
    monkeypatch.setattr(convert_teacher, "samples", lambda *_: [])
    assert convert_teacher.label(actor, v) is None
