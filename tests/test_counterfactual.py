from hashlib import sha256
from random import Random

import pytest
import torch

from junqi.envs.game import View
from junqi.search.tree import Simulation
from junqi.training.games import Table, play
from scripts.counterfactual import (
    Intervention,
    alternatives,
    features,
    network,
    prefixes,
    targets,
)
from scripts.scale_play import half


def example():
    board = [0] * 60
    board[25], board[35], board[30], board[31] = -13, 10, 2, 1
    return View(tuple(board), (False,) * 60, 0, ((35, 25), (30, 25), (31, 36)))


def test_choices_and_masks():
    v = example()
    assert alternatives(v, [0.6, 0.2, 0.2]) == [0, 1, 2]
    assert alternatives(v, [0.8, 0, 0.2]) == [0, 2]
    assert alternatives(v, [0.8, 0.2, 0]) == [0, 1]
    assert not alternatives(v, [1, 0, 0])
    assert not alternatives(v, [0.1, 0.6, 0.3])
    assert len(features(v, [0.8, 0.2, 0], [0, 1])[0]) == 36
    assert targets(dict(scores=[0.5, 1, 0])) == [0.5, -0.5]


def test_delta_threshold_and_frozen_model_check(tmp_path):
    base = tmp_path / "model"
    base.write_bytes(b"a")
    head = tmp_path / "head.pt"
    model = network()
    for p in model.parameters():
        p.data.zero_()
    torch.save(dict(base=sha256(b"a").hexdigest(), weights=model.state_dict(), threshold=0.0), head)
    agent = Intervention(base, head)
    p = [0.6, 0, 0.4]
    assert agent.refine(None, example(), p) == p
    agent.head[-2].bias.data.fill_(1)
    assert agent.refine(None, example(), p) == [0.0, 0.0, 1.0]
    base.write_bytes(b"b")
    with pytest.raises(ValueError, match="frozen"):
        Intervention(base, head)


@pytest.mark.parametrize("side", [0, 1])
def test_reject_held_out_on_either_side(side):
    halves = [half(Random(i), "test" if side == i else "train", "screen") for i in range(2)]
    with pytest.raises(ValueError, match="training layouts"):
        list(prefixes(dict(initial=[-x for x in halves[1][::-1]] + halves[0])))


def test_branch_origin_and_terminal_reward():
    rng = Random(3100)
    tables = []
    for i in range(20):
        a, b = [half(rng, "train", "advanced") for _ in range(2)]
        tables.append(Table(i + 1, [-x for x in b[::-1]] + a, i % 2, ("rule", "rule")))
    play(tables, {}, rng)
    seen = set()
    for t in tables:
        for _, ply, v, board in prefixes(t.record()):
            sim = Simulation(board, v.history)
            side = t.events[ply][0]
            seen.add(side)
            assert sim.decision() == v
            for _, i, j, *_ in t.events[ply:]:
                if side:
                    i, j = 59 - i, 59 - j
                sim.game.step((i, j))
            expected = 0 if t.result[0] == 2 else (1 if t.result[0] == side else -1)
            assert sim.game.get_rewards()[0] == expected
    assert seen == {0, 1}


def test_pooled_scores_and_disjoint_confirmations(tmp_path):
    from junqi.training.storage import append
    from scripts.counter_audit import pooled

    for k in ("a", "b"):
        (tmp_path / k).mkdir()
        data = [dict(initial=[k, i // 2], first=i % 2, result=[1]) for i in range(32)]
        append(tmp_path / k / "0000-control.jsonl", data)
        append(
            tmp_path / k / "0000-new.jsonl", [dict(r, result=[0 if k == "a" else 2]) for r in data]
        )
    seen = set()
    assert pooled(tmp_path, seen)["score"] == 0.75
    with pytest.raises(ValueError, match="reused"):
        pooled(tmp_path, seen)
