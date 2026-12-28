"""Colour symmetry, public-only selection and fixed defensive vetoes."""

import json
from pathlib import Path
from random import Random
from types import SimpleNamespace

import pytest
import torch

from junqi.agents.inference import probabilities
from junqi.envs.game import deal, reconstruct
from junqi.models.outcome import Outcome, features, restore
from junqi.models.policy import load_actor
from junqi.search import horizon
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard
from junqi.training.games import Table, play
from scripts.build_verified import build
from scripts.fit_outcome import sample
from scripts.safe_replay import alternate
from scripts.teach_probe import best

WEB = Path(__file__).parents[1] / "junqi/web"
CASES = json.loads(Path(__file__).with_name("outcome_cases.json").read_text())


def view(r, side=0):
    own = [0] * 30 + r["own"]
    events = r["events"]
    if side:
        own = own[::-1]
        events = [
            [1 - p, 59 - i, 59 - j, k, 59 - b if b >= 0 else b, 59 - a if a >= 0 else a]
            for p, i, j, k, a, b in events
        ]
    return reconstruct(own, side, events[0][0], events)


def test_colour_antisymmetry_and_invalid_parameters():
    b = deal(Random(57), "train")
    a = features(b, 0, 0)
    assert a == features([-r for r in b[::-1]], 1, 0)[::-1]
    net = restore(Outcome().state_dict())
    x = torch.tensor([a, a[::-1]], dtype=torch.float32)
    assert net(x).sum().item() == pytest.approx(0, abs=1e-6)
    assert not net.training and not any(p.requires_grad for p in net.parameters())
    for bad in [
        torch.zeros_like(net.scale),
        torch.full_like(net.scale, float("nan")),
        torch.ones(3),
    ]:
        with pytest.raises(ValueError):
            restore(dict(net.state_dict(), scale=bad))
    with pytest.raises(ValueError):
        restore({})


def test_terminal_label_comes_from_the_replayed_game():
    rng = Random(47)
    table = Table(1, deal(rng, "train"), 1, ("random", "random"))
    play([table], {}, rng)
    r = table.record()
    x, p, y = sample([r])
    assert len(x) == len(p) == len(y) == min(len(r["events"]), 12)
    assert all(y == (0.5 if r["result"][0] == 2 else int(r["result"][0] == 0)))
    with pytest.raises(ValueError, match="terminal"):
        sample([dict(r, result=[9, "invalid"])])
    with pytest.raises(ValueError, match="trajectory"):
        events = [list(e) for e in r["events"]]
        events[-1][3] = 99
        sample([dict(r, events=events)])


def test_confirmation_requires_both_world_batches_and_preserves_input(monkeypatch):
    v = view(CASES[0])
    ev = Evidence(v.history)
    g = Guard(v, ev)
    first, second = (5, 6), (5, 11)
    i, j = map(v.actions.index, (first, second))
    dist = [0.0] * len(v.actions)
    dist[i] = 1.0
    assert horizon.permit(v, g, (first, second))
    rows = [object(), object()]

    def attempt(gains):
        seen = []

        def vote(actor, obs, evidence, pred, actions, tag):
            assert obs == v and actions == (first, second)
            seen.append((pred, tag))
            return gains[len(seen) - 1]

        monkeypatch.setattr(horizon, "compare", vote)
        result = horizon.reconsider(None, v, ev, g, *rows, dist, second)
        assert dist[i] == 1 and dist[j] == 0
        return best(v, result), seen

    assert attempt([None])[0] == first
    assert attempt([0.1, 0])[0] == first
    assert attempt([0.1, -0.1])[0] == first
    assert attempt([0.1, 0.01]) == (
        second,
        [(rows[0], "outcome"), (rows[1], "outcome-check")],
    )
    tied = next(k for k in range(len(dist)) if k not in (i, j))
    dist[tied] = 1.0
    assert attempt([]) == (v.actions[min(i, tied)], [])
    dist[tied] = 0.0
    g.danger = {52}
    assert attempt([]) == (first, [])


def test_terminal_value_and_infeasible_draw_are_not_network_estimates(monkeypatch):
    def terminal(sign):
        game = SimpleNamespace(
            is_terminal=lambda: True, get_rewards=lambda: [sign, -sign]
        )
        return SimpleNamespace(game=game)

    assert horizon.estimate(None, list(map(terminal, (-1, 0, 1)))) == [0, 0.5, 1]

    def invalid(*args, **kwargs):
        raise ArithmeticError

    monkeypatch.setattr(horizon, "assignments", invalid)
    assert horizon.compare(None, None, None, None, None, "test") is None


def test_build_and_replay_both_mine_cases(tmp_path):
    if not (WEB / "tactic016.pt").exists():
        pytest.skip("optional 016 weights")
    out = tmp_path / "actor.pt"
    state = tmp_path / "net.pt"
    torch.save(Outcome().state_dict(), state)
    with pytest.raises(ValueError, match="posterior"):
        build(WEB / "tactic016.pt", out, outcome=state)
    net = WEB.parents[1] / "experiments/outcome.pt"
    if not net.exists() or not (WEB / "replies045.json").exists():
        pytest.skip("optional 045 and 047 weights")
    build(
        WEB / "tactic016.pt",
        out,
        committed=True,
        material=WEB / "exchange037.json",
        counter=1,
        extend=True,
        replies=WEB / "replies045.json",
        advantage=WEB / "advantage045.json",
        posterior=WEB / "posterior046.json",
        outcome=net,
    )
    actor = load_actor(out)
    for case in CASES:
        v = view(case)
        assert v == view(case, 1)
        dist = probabilities(actor, v)
        assert best(v, dist) == tuple(case["expected"])
        hits = set()
        for board, other in alternate(v, Random(57029)):
            assert other == v and probabilities(actor, other) == dist
            hits.add(board[6] == -11)
            if len(hits) == 2:
                break
        assert len(hits) == 2


def test_paired_loss_uses_common_world_pairs_and_fixed_scores():
    from junqi.models.outcome import WIDTH
    from scripts.fit_contrast import objective

    x = torch.zeros((1, 4, 2, WIDTH))
    fixed = torch.tensor([[0.0, 1.0, 0.5, 1.0]])
    target = torch.tensor([[0.25, 1.0]])
    net = Outcome()
    delta, level = objective(net, x, fixed, target)
    assert delta.item() == level.item() == 0
    # Rearranging by action instead of interleaving common worlds is wrong.
    assert objective(net, x, fixed[:, [0, 2, 1, 3]], target)[0].item() > 0
    fixed[:] = -1
    diff, level = objective(net, x, fixed, target)
    assert diff.item() == pytest.approx(0.75**2)
    assert level.item() == pytest.approx(0.125**2)


def test_no_change_if_raid_rate_increases(monkeypatch):
    from junqi.search.evidence import ORIGINS

    v = view(CASES[0])
    board, _ = next(alternate(v, Random(57)))
    ranks = [-board[i] for i in ORIGINS]
    monkeypatch.setattr(horizon, "assignments", lambda *a, **kw: [ranks] * 8)
    monkeypatch.setattr(horizon, "raids", lambda *a: [False, True])
    assert (
        horizon.compare(None, v, Evidence(v.history), None, ((5, 6), (5, 11)), "raid")
        is None
    )
