"""Counterexamples and full masked-probability tests for 083."""

import json
from pathlib import Path

import pytest
import torch

from junqi.agents.inference import neural_prior, probabilities
from junqi.envs.game import reconstruct, rotate
from junqi.models.policy import load_actor
from junqi.models.reaction import WIDTH, Reaction, encode
from junqi.search.corridor import Outlook, assess
from junqi.search.guard import after
from junqi.search.rescue import Defence
from junqi.search.timing import TimingSearch, suitable
from junqi.search.tree import Simulation
from scripts.afterstate_pairs import load
from scripts.fit_reaction import batch, index, split
from scripts.mine_flip import worlds
from scripts.teach_probe import best

ROOT = Path(__file__).parents[1] / "experiments"
MOVES = [
    (22, (9, 7), (51, 46), (51, 46)),
    (149, (50, 5), (41, 40), None),
    (205, (10, 5), (10, 30), None),
    (247, (10, 5), (10, 30), (10, 50)),
]


def view(n):
    raw = json.loads(Path(__file__).with_name("timing_examples.json").read_text())[
        str(n)
    ]
    assert set(raw) == {"own", "first", "events"}
    return reconstruct([0] * 30 + raw["own"], 0, raw["first"], raw["events"])


@pytest.mark.parametrize(("n", "old", "stage", "selected"), MOVES)
def test_rival_actions_generated_without_private_army(n, old, stage, selected):
    torch.set_num_threads(1)
    v = view(n)
    replies = []
    for b, u in worlds(v, 6, 83142):
        sim = Simulation(b, u.history)
        sim.move(stage)
        post = after(list(u.board), *stage)
        history = u.history + ((0, *stage, 0, post[stage[1]], -1, -1),)
        ms, x = encode(post, history, v.quiet + 1)
        assert len(ms) == len(x) and all(len(row) == WIDTH for row in x)
        actual = {rotate(h, 1) for h in sim.decision().actions}
        assert actual <= set(ms)
        replies.append((ms, x))
    assert replies[0] == replies[1]
    post[6] = -11
    with pytest.raises(ValueError):
        encode(post, history, v.quiet + 1)


def test_no_gate_for_isolated_last_engineer_or_unreliable_route():
    x = Outlook(0.9, 0.95, 0.8, 0.75, 0.7)
    assert not suitable(x, True) and suitable(x, False)
    assert not suitable(Outlook(0.65, 0.95, 0.1, 0, 0), False)
    assert not suitable(None, False)
    v = view(205)
    g = Defence(v).guard
    with pytest.raises(ValueError):
        assess(Reaction(), v, g.known, (10, 5), 6)


def test_ragged_training_cannot_score_padding_or_cross_layout_groups():
    meta = torch.tensor([[5, 0, 4, 2, 1, 0], [5, 1, 8, 1, 0, 1], [6, 1, 1, 3, 1, 0]])
    data = {"meta": meta, "x": torch.arange(WIDTH * 6).reshape(6, WIDTH).float() / 100}
    indexed = index(data)
    fit, held = split(meta)
    assert fit.tolist() == [2] and held.tolist() == [0, 1]
    net = Reaction()
    logits, y = batch(net, indexed, torch.tensor([1, 2, 0]))
    assert y.tolist() == [0, 1, 1]
    assert torch.isneginf(logits[0, 1:]).all()
    torch.testing.assert_close(logits[1], net(data["x"][3:]))
    meta[1, 4] = 1
    with pytest.raises(ValueError):
        index(data)


@pytest.mark.parametrize(("n", "old", "stage", "selected"), MOVES)
def test_open_reroute_or_keep_against_inverted_target(n, old, stage, selected):
    if not (ROOT / "083.pt").exists():
        pytest.skip("requires frozen 083")
    torch.set_num_threads(1)
    base = load_actor(ROOT / "061.pt")
    trial = load_actor(ROOT / "083.pt")
    v = view(n)
    baseline = probabilities(base, v)
    assert best(v, baseline) == old
    prior = neural_prior(trial, v)
    s = trial.search
    plan = s.evaluate(v, old, prior)
    assert (plan.route, plan.selected, plan.target) == (stage, selected, 6)
    first = plan.attempts[0][1]
    if n == 149:
        assert first.floor > 0.85 and first.stranded > 0.8
    if n == 205:
        assert all(y.floor < 2 / 3 for _, y in plan.attempts)
    if n == 247:
        assert first.floor < 2 / 3 <= plan.attempts[-1][1].floor
    assert s.refine(trial, v, prior, allow_rescue=False) == base.search.refine(
        base, v, prior, allow_rescue=False
    )
    dist = probabilities(trial, v)
    assert best(v, dist) == (selected or old)
    if selected is None:
        assert dist == baseline
    for _, u in worlds(v, 6, 83142):
        assert probabilities(trial, u) == dist


def test_checkpoint_cannot_be_activated_with_partial_models():
    if not (ROOT / "083.pt").exists():
        pytest.skip("requires frozen 083")
    data = load(ROOT / "083.pt")
    with pytest.raises(ValueError):
        TimingSearch(dict(data, reaction083={}))
    with pytest.raises(ValueError):
        TimingSearch(dict(data, support082=dict(data["support082"], gain=None)))
    with pytest.raises(ValueError):
        TimingSearch(dict(data, unknown=True))


def flag_case():
    raw = json.loads(Path(__file__).with_name("flag_timing.json").read_text())
    assert set(raw) == {"own", "first", "events"}
    return reconstruct([0] * 30 + raw["own"], 0, raw["first"], raw["events"])


def test_flag_tempo_requires_a_confirmed_target_and_an_actual_delay():
    from scripts.flag_timing import delays

    v = flag_case()
    old, stage = (5, 6), (59, 54)
    assert v.board[1] == -12 and old in v.actions and stage in v.actions
    known = Defence(v).guard.known
    assert delays(v.board, known, old, stage)
    assert not delays(v.board, known, old, old)
    assert not delays(v.board, known, stage, old)
    hidden = list(v.board)
    hidden[1] = -13
    assert not delays(hidden, {**known, 1: {11, 12}}, old, stage)
    assert delays(hidden, known, old, stage)


def test_optional_flag_guard_preserves_the_original_distribution():
    from scripts.flag_timing import FlagTimingSearch

    if not (ROOT / "083.pt").exists():
        pytest.skip("requires frozen 083")
    torch.set_num_threads(1)
    base = load_actor(ROOT / "061.pt")
    trial = load_actor(ROOT / "083.pt")
    v = flag_case()
    baseline = probabilities(base, v)
    assert best(v, baseline) == (5, 6)
    assert best(v, probabilities(trial, v)) == (59, 54)
    trial.search = FlagTimingSearch(load(ROOT / "083.pt"))
    for _, u in worlds(v, 7, 83142):
        assert u == v and probabilities(trial, u) == baseline
