"""Only synthetic own setups and public transcripts are used as fixtures."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from junqi.envs.game import Memory, reconstruct, rotate
from junqi.models.after_value import AfterValue, encode
from junqi.search.after_score import (
    WIDTH,
    ValuePlayer,
    draw,
    observation,
    options,
    pick,
    restore,
    values,
)
from junqi.search.conversion import candidates
from junqi.search.tree import Simulation
from scripts.fit_after import pairs, save, tune
from scripts.window_audit import worlds

BASE = Path(__file__).parents[1] / "experiments" / "061.pt"


def fixture(name="safe"):
    row = json.loads(Path(__file__).with_name("protected_cases.json").read_text())[name]
    events = row["events"]
    own = [0] * 30 + row["own"]
    v = reconstruct(own, 0, events[0][0], events)
    return v, tuple(row["old"]), tuple(row["attack"]), own, events


def mirror(events):
    return [
        [
            1 - p,
            *rotate((i, j), 1),
            k,
            59 - y if y >= 0 else -1,
            59 - x if x >= 0 else -1,
        ]
        for p, i, j, k, x, y in events
    ]


def test_masked_afterstate_same_across_seats_and_hidden_assignments():
    v, old, _, own, events = fixture("reply")
    rows = []
    for _, b in worlds(v, 930013):
        s = Simulation(b, v.history)
        assert s.decision() == v
        s.move(old)
        x = observation(s)
        assert x[-1] == -1 and len(x) == WIDTH + 1
        rows.append(x)
        mem = Memory(own[::-1], 1, 1 - events[0][0])
        for e in mirror([*events, s.prefix[0]]):
            mem.push(e)
        assert encode(mem.board[::-1], mem.history, mem.quiet) == x[:-1]
    assert len(rows) == 2 and rows[0] == rows[1]


def test_rejects_private_ranks_wrong_turn_and_wrong_state():
    v, old, new, _, _ = fixture()
    b = list(v.board)
    b[b.index(-13)] = -8
    with pytest.raises(ValueError, match="unmasked"):
        encode(b, v.history, v.quiet)
    with pytest.raises(ValueError, match="unmasked"):
        draw(None, replace(v, board=tuple(b)), [old, new])
    with pytest.raises(ValueError, match="afterstate"):
        encode(v.board, v.history, v.quiet)
    with pytest.raises(ValueError, match="afterstate"):
        encode(v.board, v.history, 70)
    with pytest.raises(ValueError, match="legal"):
        draw(None, v, [(0, 0)])
    with pytest.raises(ValueError, match="requires"):
        candidates(v, old, extended=True)


@pytest.mark.parametrize("name", ["risk", "reply", "safe"])
def test_expanded_search_preserves_safety_certificate(name):
    v, old, new, _, _ = fixture(name)
    assert (new in options(v, old)) == (name == "safe")


def test_exact_terminal_payoff_preempts_prediction():
    v, _, new, _, _ = fixture()
    labels = []
    for _, b in worlds(v, 930023):
        s = Simulation(b, v.history)
        s.move(new)
        labels.append(observation(s)[-1])
        if s.game.is_terminal():
            assert observation(s) == [0.0] * WIDTH + [1.0]
    # A certified capture can still leave an enemy piece mobile.
    assert sorted(labels) == [-1.0, 1.0]
    net = AfterValue(WIDTH)
    x = torch.zeros(1, 2, 3, WIDTH + 1)
    x[..., -1] = torch.tensor([[[1, 0.5, 0], [1, 1, 1]]])
    assert values(net, x).tolist() == [[0.5, 1.0]]


def test_consensus_respects_disagreement_minimum_gain_and_order():
    prior = (11, 12)
    choices = [(11, 10), (7, 8), (21, 20)]
    scores = torch.tensor(
        [[0.3, 0.99, 0.32, 0.35], [0.3, 0.9, 0.31, 0.36], [0.3, 0.3, 0.33, 0.34]]
    )
    assert pick(prior, choices, scores) == choices[2]
    assert pick(prior, choices[:2], scores[:, :3]) == prior
    scores[:, 1] = scores[:, 3]
    assert pick(prior, choices, scores) == choices[0]


def test_training_aligns_labels_and_averages_teacher_per_decision(tmp_path):
    key = {"n": 17, "side": 0, "t": 35}
    teacher = {"moves": [[0, 1], [1, 2]], "pairs": [{"full": [1, 0.5]}] * 32}
    x = tmp_path / "features.pt"
    y = tmp_path / "labels"
    t = tmp_path / "teacher"
    states = torch.zeros(2, 2, 32, WIDTH + 1)
    states[..., -1] = -1
    states[:, 1, :, 0] = 1
    torch.save({"keys": [key], "teachers": [teacher["moves"]], "features": states}, x)
    y.write_text(json.dumps({**key, "base": 0.5, "line": {"score": 1}}) + "\n")
    t.write_text(json.dumps(teacher))
    features, labels = pairs(x, y, [t])
    assert labels.tolist() == [[0.5, 1], [1, 0.5]]
    assert features.equal(states)
    with pytest.raises(ValueError, match="mismatched pair"):
        y.write_text(json.dumps({**key, "side": 1}) + "\n")
        pairs(x, y, [t])
    y.write_text(json.dumps({**key, "base": 0, "line": {"score": 1}}) + "\n")
    t.write_text(json.dumps({**teacher, "moves": teacher["moves"][::-1]}))
    with pytest.raises(ValueError, match="mismatched teacher"):
        pairs(x, y, [t])


def test_tuning_and_checkpoint_roundtrip(tmp_path):
    with torch.random.fork_rng():
        torch.manual_seed(93)
        net = AfterValue(WIDTH)
        states = torch.zeros(1, 2, 32, WIDTH + 1)
        states[..., -1] = -1
        states[:, 1, :, 0] = 1
        old = values(net, states).diff().item()
        tune(net, states, torch.tensor([[0.0, 1.0]]))
        assert values(net, states).diff().item() > old
        path = tmp_path / "weights"
        save([net] * 3, path)
        assert torch.equal(values(net, states), values(restore(path)[1], states))
        broken = tmp_path / "broken"
        save([net], broken)
        with pytest.raises(ValueError, match="three seeds"):
            restore(broken)


@pytest.mark.skipif(not BASE.is_file(), reason="requires frozen 061")
def test_real_prior_draw_and_public_api_in_both_seats(tmp_path):
    torch.set_num_threads(1)
    path = tmp_path / "values"
    save([AfterValue(WIDTH) for _ in range(3)], path)
    player = ValuePlayer(BASE, path)
    v, old, new, own, events = fixture()
    features = draw(player.actor, v, [old, new])
    assert features.shape == (2, 32, WIDTH + 1)
    assert torch.equal(features, draw(player.actor, v, [new, old]).flip(0))
    assert player.choose(own, 0, events[0][0], events) == new
    assert player.choose(own[::-1], 1, 1 - events[0][0], mirror(events)) == rotate(
        new, 1
    )


def test_deviation_report_counts_rejected_candidates_and_unchanged_scores():
    from scripts.after_report import metrics

    y = torch.tensor([[0.0, 1.0], [1.0, 0.0], [0.5, 0.5], [1.0, 0.0]])
    scores = torch.tensor([[[0.4, 0.7], [0.5, 0.6], [0.5, 0.6], [0.6, 0.2]]] * 3)
    scores[1, 1, 1] = 0.5
    out = metrics(scores, y)
    assert out["correct_sign_on_changes"] == 2
    assert out["selected"] == 2 and out["better"] == 1 and out["worse"] == 0
    assert out["net_points"] == 1
