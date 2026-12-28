"""The critic uses traces on sampled worlds, never the referee's unseen ranks."""

from pathlib import Path
from random import Random
from types import SimpleNamespace

import pytest
import torch

from junqi.envs.game import deal, replay
from junqi.models.leaf import GLOBAL, STATIC, Continuation, features, restore, traces
from junqi.models.outcome import features as original
from junqi.models.policy import load_actor
from junqi.search.tree import Search
from junqi.training.games import Table, play
from scripts.build_verified import build
from scripts.leaf_examples import losses, sample


def game():
    rng = Random(51)
    table = Table(5, deal(rng, "train"), 1, ("random", "random"))
    play([table], {}, rng)
    return table.record()


def test_traces_follow_survivors_and_ignore_private_field():
    history = [
        [0, 32, 27, 1, -1, -1],
        [1, 22, 27, 2, -1, -1],
        [0, 27, 28, 0, -1, -1],
        [1, 20, 25, 3, 56, -1],
    ]
    steps, kills, last, flags = traces(history)
    assert sum(steps) == steps[28] == 2
    assert sum(kills) == kills[28] == 2
    assert last == -1 and flags == [1, 0]
    # The simulation's seventh field convention inserts the observing
    # side's private piece immediately before the two public flag locations.
    assert traces(history) == traces([(*e[:4], 99, *e[4:]) for e in history])


def test_rotated_leaf_swaps_risks_and_complements_value():
    row = game()
    t = min(24, len(row["events"]) - 1)
    board, turn, quiet = replay(row, stop=t).get_global_state()
    history = row["events"][:t]

    def inv(c):
        return 59 - c if c >= 0 else c

    flipped = [
        [1 - p, 59 - i, 59 - j, k, inv(b), inv(a)] for p, i, j, k, a, b in history
    ]
    a = features(board, turn, quiet, history)
    b = features([-x for x in board[::-1]], 1 - turn, quiet, flipped)
    assert a == b[::-1]
    assert [x[:GLOBAL] for x in a] == original(board, turn, quiet)
    without = features(board, turn, quiet, [])
    assert [r[:STATIC] for r in without] == [r[:STATIC] for r in a]
    assert without != a
    net = restore(Continuation().state_dict())
    assert not net.training and not any(p.requires_grad for p in net.parameters())
    value, risk = net(torch.tensor([a, b], dtype=torch.float32))
    torch.testing.assert_close(value[0], -value[1])
    torch.testing.assert_close(risk[0], risk[1].flip(0))


def test_future_targets_are_strictly_after_the_input():
    row = game()
    x, _, y, risk = sample([row])
    assert all(y == (0.5 if row["result"][0] == 2 else int(row["result"][0] == 0)))
    n = len(row["events"])
    steps = sorted(Random(57081 + row["game"]).sample(range(n), min(12, n)))
    for k, t in enumerate(steps):
        g = replay(row, stop=t)
        board, turn, quiet = g.get_global_state()
        assert x[k].tolist() == features(board, turn, quiet, row["events"][:t])
        for event in row["events"][t : t + 4]:
            g.step(tuple(event[1:3]))
        after = g.get_global_state()[0]
        for side, sign in enumerate((1, -1)):
            for col, ranks in enumerate(((7, 8, 9), (1,), (9,))):

                def count(b, ranks=ranks, sign=sign):
                    return sum(b.count(r * sign) for r in ranks)

                assert risk[k, side, col] == (count(board) > count(after))
    with pytest.raises(ValueError, match="terminal"):
        sample([{**row, "result": [4, "unknown"]}])
    assert losses([10, -9], [0, 0, 1, 3]).tolist() == [[0, 0, 0], [1, 0, 1]]
    assert losses([1, -9], [0, 0, 1, 2]).tolist() == [[0, 1, 0], [0, 0, 0]]


def test_backup_uses_both_logits_and_never_calls_critic_on_terminal_leaf():
    row = game()
    done = replay(row)
    live = replay(row, stop=0)
    calls = []

    def net(x):
        calls.append(x.shape[0])
        return torch.tensor([1.5]), None

    model = SimpleNamespace(leaf=net, outcome=lambda x: torch.tensor([-0.5]))
    node = SimpleNamespace(total=[0.0, 0.0])
    batch = [
        SimpleNamespace(game=g, history=[], path=[(node, i)])
        for i, g in enumerate([done, live])
    ]
    Search.backup(model, batch)
    assert node.total == pytest.approx(
        [(1 + done.get_rewards()[0]) / 2, torch.tensor(0.5).sigmoid().item()]
    )
    Search.backup(model, batch[:1])
    assert calls == [1]


def test_invalid_weights_and_policy_mix(tmp_path):
    state = Continuation().state_dict()
    for bad in (
        torch.zeros_like(state["scale"]),
        torch.tensor(0),
        None,
        torch.full_like(state["scale"], float("nan")),
    ):
        with pytest.raises(ValueError):
            restore({**state, "scale": bad})
    web = Path(__file__).parents[1] / "junqi/web"
    target = tmp_path / "bad.pt"
    payload = torch.load(web / "tactic010.pt", map_location="cpu", weights_only=True)
    torch.save({**payload, "leaf051": state}, target)
    with pytest.raises(ValueError, match="050 control"):
        load_actor(target)
    if (web / "tactic016.pt").exists():
        with pytest.raises(ValueError, match="050 control"):
            build(web / "tactic016.pt", target, leaf=tmp_path / "missing.pt")


def test_root_moves_on_alternate_armies():
    import json

    from junqi.envs.game import reconstruct
    from scripts.safe_replay import invariant
    from scripts.teach_probe import best

    d = Path(__file__).parents[1] / "experiments"
    paths = [d / name for name in ("050.pt", "051.pt", "051S.pt")]
    if not all(path.exists() for path in paths):
        pytest.skip("optional 050 and 051 models")
    torch.set_num_threads(1)
    models = list(map(load_actor, paths))
    assert models[0].search.leaf is None
    assert not models[2].search.leaf.embed[0].weight[:, STATIC:].count_nonzero()
    cases = json.loads(Path(__file__).with_name("leaf_cases.json").read_text())
    expected = [
        [(50, 10), (50, 20), (50, 20)],
        [(32, 27), (32, 36), (32, 36)],
        [(36, 30), (36, 30), (35, 30)],
    ]
    for case, moves in zip(cases, expected, strict=True):
        events = case["events"]
        v = reconstruct([0] * 30 + case["own"], 0, events[0][0], events)
        assert [best(v, invariant(a, v, Random(62460))) for a in models] == moves


def test_probe_receives_only_masked_view():
    from junqi.envs.game import reconstruct
    from junqi.models.outcome import Outcome
    from scripts.leaf_probe import predict
    from scripts.safe_replay import alternate

    v = reconstruct([0] * 30 + deal(Random(325), "test")[30:], 0, 0, [])
    draws = list(alternate(v, Random(87)))
    assert len({tuple(b) for b, _ in draws}) > 1
    search = SimpleNamespace(
        distribution=lambda *_: torch.full((25, 12), 1 / 12),
        leaf=Continuation(),
        outcome=Outcome(),
        value=lambda b: torch.zeros(len(b)),
    )
    static = Continuation()
    means, risk = predict(v, search, static)
    assert len(means) == 5 and means[0] == 0.5 and len(risk) == 3
    assert all(0 <= x <= 1 for x in means + risk)
    for _, other in draws[:2]:
        assert predict(other, search, static) == (means, risk)
