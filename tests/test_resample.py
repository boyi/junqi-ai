"""Budget, shared public draws, tactical post-processing and the turn 21 regression."""

import json
from pathlib import Path
from random import Random
from unittest.mock import Mock, patch

import pytest
import torch

from junqi.agents.inference import probabilities
from junqi.envs.game import reconstruct
from junqi.models.policy import load_actor
from junqi.search.resample import BATCHES, close, combine
from junqi.search.safety import choices
from junqi.search.tree import Search
from scripts.afterstate_pairs import load
from scripts.resample_pairs import build, checked, setup
from scripts.safe_replay import invariant
from scripts.teach_probe import best


@pytest.mark.parametrize(
    ("scores", "active"),
    [
        ([1.0], False),
        ([0.25, 0.75], False),
        ([0.72, 0.14, 0.14], False),
        ([0.15, 0.15, 0.70], True),
        ([0.30, 0.30, 0.40], True),
        ([0.375, 0.5, 0.125], True),
        ([0.374, 0.5, 0.126], False),
    ],
)
def test_repeat_budget(scores, active):
    draw = Mock(return_value=scores)
    assert close(scores) is active
    result = combine(scores, draw)
    assert result == pytest.approx(scores)
    if active:
        assert [x.args for x in draw.call_args_list] == [(tag,) for tag in BATCHES]
        assert len(set(BATCHES)) == 2 and all(BATCHES)
    else:
        assert result is scores
        draw.assert_not_called()


def test_average_aligns_pruned_moves_without_choosing_per_board():
    initial = [0.52, 0.48, 0.0]
    other = [[0.15, 0.0, 0.85], [0.0, 0.59, 0.41]]
    pooled = combine(initial, Mock(side_effect=other))
    assert pooled == pytest.approx([0.67 / 3, 1.07 / 3, 1.26 / 3])
    assert sum(pooled) == pytest.approx(1)
    assert initial == [0.52, 0.48, 0.0]
    with pytest.raises(ValueError):
        combine(initial, lambda _: [1.0])


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    root = Path(__file__).parents[1] / "experiments"
    base, parent = root / "061.pt", root / "075.pt"
    if not (base.exists() and parent.exists()):
        pytest.skip("requires frozen 061 and 075")
    torch.set_num_threads(1)
    model = tmp_path_factory.mktemp("model") / "candidate.pt"
    build(base, parent, model)
    return base, parent, model


def test_parent_and_switch_validation(files, tmp_path):
    base, parent, model = files
    setup(base, parent, model)
    with pytest.raises(ValueError, match="requires a 075"):
        Search(dict(load(base), resample076=True))
    for invalid in (False, 1, "yes", None):
        with pytest.raises(ValueError, match="requires a 075"):
            Search(dict(load(parent), resample076=invalid))
    with pytest.raises(ValueError, match="expected only"):
        checked(base, model)
    with pytest.raises(FileExistsError):
        build(base, parent, model)
    changed = tmp_path / "changed.pt"
    torch.save({**load(model), "extra": True}, changed)
    with pytest.raises(ValueError, match="unexpected change"):
        setup(base, parent, changed)


def public_case():
    r = json.loads(Path(__file__).with_name("afterstate_case.json").read_text())
    return reconstruct([0] * 30 + r["own"], 0, r["first"], r["events"])


def test_public_turn_21_repeats_all_three_batches_before_defence(files):
    _, parent, model = files
    v = public_case()
    original, candidate = load_actor(parent), load_actor(model)
    single = original.search._search
    with patch.object(original.search, "_search", wraps=single) as called:
        assert best(v, probabilities(original, v)) == (40, 20)
        assert called.call_count == 1
    query = candidate.search._search
    calls = []

    def trace(actor, view, *args, **kwargs):
        result = query(actor, view, *args, **kwargs)
        calls.append((view, kwargs.get("tag", b""), result))
        return result

    with patch.object(candidate.search, "_search", trace):
        decision = best(v, probabilities(candidate, v))
    assert [tag for view, tag, _ in calls if view == v] == [b"", *BATCHES]
    assert len({tuple(p) for _, _, p in calls}) > 1
    assert decision == (40, 15) and decision in choices(v)
    assert best(v, invariant(candidate, v, Random(7621))) == decision


def test_rescue_baseline_does_not_repeat(files):
    _, parent, model = files
    v = public_case()
    a, c = load_actor(parent), load_actor(model)
    with patch.object(c.search, "_search", wraps=c.search._search) as called:
        assert a.search.baseline_move(a, v) == c.search.baseline_move(c, v)
    assert called.call_count == 1
    assert not called.call_args.kwargs.get("tag")


def test_counterattack_near_own_flag_before_an_uncertain_raid(files):
    # Post-hoc regression from the new swaps. No opponent setup or future moves.
    from junqi.search.evidence import Evidence
    from junqi.search.guard import Guard

    r = json.loads(Path(__file__).with_name("resample_case.json").read_text())
    assert set(r) == {"events", "first", "own"}
    assert len(r["own"]) == 30 and len(r["events"]) == 35
    v = reconstruct([0] * 30 + r["own"], 0, r["first"], r["events"])
    attack, defend = (9, 8), (47, 52)
    evidence = Guard(v, Evidence(v.history))
    assert v.board[58] == 12 and v.board[47] == v.board[9] == 7
    assert {1, 11} <= evidence.known[8]
    assert evidence.known[52] == {6, 7, 8, 9}
    assert attack in v.actions and defend in choices(v)
    for path, expected in zip(files, (attack, defend, defend), strict=True):
        assert best(v, invariant(load_actor(path), v, Random(76036))) == expected
