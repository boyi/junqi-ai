"""Outcome targets belong to the referee. Move selection gets only a public view."""

import json
from pathlib import Path
from random import Random
from types import SimpleNamespace

import pytest
import torch

from junqi.envs.game import deal, reconstruct, replay
from junqi.models.afterstate import WIDTH, Afterstate, encode, evaluate, restore
from junqi.models.policy import load_actor
from junqi.search.tree import Search, Simulation, estimates
from junqi.training.branches import decision
from junqi.training.games import Table, play
from scripts.afterstate_pairs import build, load
from scripts.fit_afterstate import canonical, checked, fit
from scripts.safe_replay import invariant


def game():
    rng = Random(75)
    table = Table(3, deal(rng, "train"), 0, ("random", "random"))
    play([table], {}, rng)
    return table.record()


def test_both_seats_and_visible_trace_only():
    r = game()
    t = min(26, len(r["events"]) - 1)
    b, p, q = replay(r, t).get_global_state()
    hist = r["events"][:t]
    x = encode(b, p, q, hist)
    assert x == encode(b, p, q, [(*e[:4], 999, *e[4:]) for e in hist])

    def rotate(i):
        return 59 - i if i >= 0 else i

    other = [
        [1 - s, 59 - i, 59 - j, o, rotate(c), rotate(h)] for s, i, j, o, h, c in hist
    ]
    assert x == encode([-v for v in b[::-1]], 1 - p, q, other)[::-1]


def test_wrong_bucket_and_duplicate_rejected():
    r = game()
    z = {"game": r}
    recorded = set()
    checked(z, False, recorded)
    b = r["initial"]
    assert canonical([-v for v in b[::-1]]) in recorded
    assert (
        canonical([j for i in range(0, 60, 5) for j in b[i : i + 5][::-1]]) in recorded
    )
    with pytest.raises(ValueError, match="duplicate"):
        checked(z, False, recorded)
    with pytest.raises(ValueError, match="split"):
        checked(z, True, set())


def test_learning_reproducible_and_colour_symmetric():
    def data(seed):
        x = torch.randn(80, 2, WIDTH, generator=torch.Generator().manual_seed(seed))
        x[:, 1, -1] = -x[:, 0, -1]
        y = (x[:, 0, 0] > x[:, 1, 0]).float()
        return x, y, torch.arange(80).reshape(40, 2)

    train, valid = data(106), data(107)
    state, report = fit(train, valid, epochs=25)
    again, info = fit(train, valid, epochs=25)
    assert report == info and all(torch.equal(state[k], again[k]) for k in state)
    assert report["epoch"] > 0
    net = restore(state)
    x = valid[0]
    torch.testing.assert_close(net(x), -net(x.flip(1)))
    assert not net.training and not any(t.requires_grad for t in net.parameters())


@pytest.mark.parametrize("scale", [0.0, -1.0, float("nan"), float("inf")])
def test_invalid_normalization_fails(scale):
    state = Afterstate().state_dict()
    state["scale"][3] = scale
    with pytest.raises(ValueError):
        restore(state)


def test_backup_preserves_terminal_result():
    r = game()
    g = replay(r)
    node = SimpleNamespace(total=[0.0, 0.0])
    batch = [
        SimpleNamespace(game=game_, history=[], path=[(node, i)])
        for i, game_ in enumerate((g, replay(r, 0)))
    ]
    s = SimpleNamespace(leaf=None, value=lambda b: torch.tensor([0.0]))
    end = (1 + g.get_rewards()[0]) / 2
    Search.backup(s, batch, [1 - end, 0.8])
    assert node.total == pytest.approx([end, 0.65])


@pytest.fixture(scope="module")
def parent():
    path = Path(__file__).parents[1] / "experiments/061.pt"
    if not path.exists():
        pytest.skip("needs frozen 061")
    torch.set_num_threads(1)
    return path


def test_zero_correction_and_hidden_replacement(parent, tmp_path):
    out = tmp_path / "test.pt"
    build(parent, out)
    actor = load_actor(out)
    s = actor.search
    r = game()
    sim = Simulation(r["initial"], ())
    sim.move(sim.decision().actions[0])
    assert evaluate(s, [sim]) == pytest.approx(list(estimates(s, [sim])))
    assert evaluate(s, [SimpleNamespace(game=replay(r))]) == [
        (1 + replay(r).get_rewards()[0]) / 2
    ]
    for t in (0, 1, 12):
        v = decision(r, t)
        assert len(invariant(actor, v, Random(t + 751))) == len(v.actions)
    with pytest.raises(ValueError, match="061 control"):
        Search({**load(out), "refuge072": "tie"})


def test_learned_critic_on_unchanged_public_prefix(parent, tmp_path):
    payload = Afterstate().state_dict()
    payload["readout.2.weight"].fill_(0.01)
    critic = tmp_path / "correction.pt"
    torch.save(payload, critic)
    out = tmp_path / "test.pt"
    build(parent, out, critic)
    actor = load_actor(out)
    assert torch.equal(
        actor.search.afterstate.readout[-1].weight, payload["readout.2.weight"]
    )
    for t in (4, 17):
        v = decision(game(), t)
        invariant(actor, v, Random(t + 1500))


def test_parent_preserves_regimental_route_from_public_turn_21(parent):
    # On 32 matched alternatives, the two routes scored 18 and 12 with 061
    # continuations. Keep this post-hoc case out of fitting and model selection.
    case = json.loads(Path(__file__).with_name("afterstate_case.json").read_text())
    assert set(case) == {"own", "first", "events"}
    assert len(case["own"]) == 30 and min(case["own"]) >= 0
    assert len(case["events"]) == 20 and all(len(e) == 6 for e in case["events"])
    view = reconstruct([0] * 30 + case["own"], 0, case["first"], case["events"])
    assert view.board[40] == 5 and {(40, 15), (40, 20)} <= set(view.actions)
    distribution = invariant(load_actor(parent), view, Random(7521))
    assert view.actions[distribution.index(max(distribution))] == (40, 15)
