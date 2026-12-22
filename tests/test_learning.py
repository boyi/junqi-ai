from dataclasses import replace
from random import Random

import pytest
import torch
import yaml

from junqi._engine import Game, formation
from junqi.agents.baselines import rule
from junqi.agents.inference import probabilities
from junqi.algorithms.ppo import gae, loss_terms
from junqi.envs import probe
from junqi.envs.game import private_setup, reconstruct, replay, view
from junqi.inspect_sample import audit
from junqi.models.policy import encode, networks
from junqi.train import train
from junqi.training.collect import trajectories
from junqi.training.games import Decision, Table, draw_opponent, play
from junqi.training.storage import records


torch.set_num_threads(1)


def test_probe_and_mirrors():
    assert probe.optimum(True) == pytest.approx(2 / 3)
    assert probe.optimum(False) == pytest.approx(0)
    for q in probe.CASES:
        assert q.features()[:2] == replace(q, mirror=not q.mirror).features()[:2]
        if q.clue == "none":
            other = replace(q, mine_at_x=not q.mine_at_x)
            assert q.features() == other.features()
            assert q.reward(0) == -other.reward(0)


def test_gae_and_clipping():
    # Red two decisions V=[.4,.2], then red takes the flag. Black V=-.3.
    # Red deltas are -.2 and .8, carry -.2+.95*.8=.56. Black delta=-.7.
    assert gae([0.4, 0.2], 1) == pytest.approx([0.56, 0.8])
    assert gae([-0.3], -1) == pytest.approx([-0.7])
    logits = torch.tensor([[0.8, 0.2], [0.2, 0.8]]).log()
    losses, *_ = loss_terms(
        logits, torch.tensor([0, 0]), torch.tensor([0.5, 0.5]).log(), torch.tensor([1.0, -1.0]), 0.2
    )
    torch.testing.assert_close(losses, torch.tensor([-1.2, 0.8]))


@pytest.mark.parametrize("kind", ["mlp", "history", "tactical", "informed"])
def test_swap_future_and_order(kind):
    torch.manual_seed(5)
    actor, _ = networks(kind)
    b = formation(10, 12)
    other = b.copy()
    i, j = next(
        (i, j) for i in range(10, 25) for j in range(10, 25) if b[i] and b[j] and b[i] != b[j]
    )
    other[i], other[j] = other[j], other[i]
    g, h = Game(b), Game(other)
    assert g.get_global_state() != h.get_global_state()
    v = view(0, g.get_observation(0), g.get_legal_actions())
    assert v == view(0, h.get_observation(0), h.get_legal_actions())
    own = private_setup(b, 0)
    events = [g.step((30, 36)), g.step((25, 21)), [0, 32, 27, 3, 56, 1]]
    v = reconstruct(own, 0, 0, events[:2])
    assert -12 not in v.board
    events[2] = [0, 34, 29, 1, -1, -1]
    assert probabilities(actor, v) == probabilities(actor, reconstruct(own, 0, 0, events[:2]))
    reverse = replace(v, actions=v.actions[::-1])
    x = encode(
        [reverse],
        history=kind == "history",
        tactical=kind == "tactical",
        informed=kind == "informed",
        pad=7,
    )
    out = actor(x).softmax(1)[0]
    assert out[-7:].sum() == 0
    assert out[:-7].tolist()[::-1] == pytest.approx(probabilities(actor, v), abs=1e-6)


def test_history_uses_only_prefix_and_own_rank():
    torch.manual_seed(13)
    actor, _ = networks("history")
    game = Game(formation(4, 5))
    v = view(0, game.get_observation(0), game.get_legal_actions())
    x = replace(v, history=((1, 25, 30, 1, 4, -1, -1),))
    y = replace(v, history=((1, 25, 30, 1, 2, -1, -1),))
    assert probabilities(actor, x) != probabilities(actor, y)
    z = replace(x, history=x.history * 5)
    out = actor(encode([x, z], history=True)).softmax(1)[0]
    assert out.tolist() == pytest.approx(probabilities(actor, x), abs=1e-6)


def test_rule_capture_and_defence():
    b = [0] * 60
    b[1], b[6], b[56], b[51], b[50] = -12, 1, 12, -13, 7
    v = view(0, (b, [False] * 60, 0), [(6, 1), (50, 51), (6, 5)])
    assert v.actions[rule(v)] == (6, 1)
    b[1] = -13
    v = replace(v, board=tuple(b))
    assert v.actions[rule(v)] == (50, 51)


def test_black_capture_and_rewards():
    b = [0] * 60
    b[56], b[30], b[51] = 12, 3, -1
    g = Game.position(b, 0)
    t = Table(1, b, 0, ("current", "current"))
    for p, action in enumerate([(30, 31), (51, 56)]):
        v = view(p, g.get_observation(p), g.get_legal_actions())
        t.traces[p].append(Decision(v, p, 0, 0.0, 0.0, []))
        t.events.append(g.step(action))
    t.result = g.result()
    batch, _ = trajectories([t], {"gamma": 1, "lam": 0.95, "device": "cpu", "kind": "mlp"})
    assert t.result == (1, "flag") and batch.advantages.tolist() == [-1.0, 1.0]


def test_frozen_opponent_and_replay():
    rng = Random(11)
    actor, critic = networks("mlp")
    old = networks("mlp")[0].eval()
    pool = ["v1", "v2", "v3", "v4", "v5"]
    assert {draw_opponent(rng, pool) for _ in range(1000)} >= {"v1", "current", "rule"}
    t = Table(1, formation(23, 56), 1, ("current", "v1"))
    play([t], {"current": actor, "v1": old}, rng, critic=critic)
    assert t.events[0][0] == 1 and t.traces[0] and not t.traces[1]
    assert replay(t.record()).result() == t.result


@pytest.mark.parametrize("config", ["self_play", "informed_ppo"])
def test_resume_and_deploy(tmp_path, config):
    cfg = yaml.safe_load(open(f"configs/{config}.yaml"))
    cfg.update(tables=2, rollout=1, decisions=1, snapshot=1, epochs=1)
    a, b = tmp_path / "resume", tmp_path / "continuous"
    train(cfg, a)
    cfg["decisions"] = next(records(a / "metrics.jsonl"))["decisions"] + 1
    train(cfg, a, True)
    train(cfg, b)
    assert list(records(a / "samples.jsonl")) == list(records(b / "samples.jsonl"))
    assert list(records(a / "replay.jsonl")) == list(records(b / "replay.jsonl"))
    for out in (a, b):
        assert audit(out, 1, 0, 2)["max_error"] < 1e-5
    left, right = [torch.load(x / "actor.pt", weights_only=True)["actor"] for x in (a, b)]
    assert all(torch.equal(left[k], right[k]) for k in left)
