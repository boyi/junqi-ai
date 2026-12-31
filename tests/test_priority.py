"""Masked regressions for the three-candidate cut and rank-balanced stress."""

import json
from dataclasses import replace
from functools import partial
from pathlib import Path

import pytest
import torch

from junqi.envs.game import reconstruct
from junqi.models.ambush import WIDTH
from junqi.models.policy import load_actor
from junqi.models.priority import Priority, infer
from junqi.search import priority
from junqi.search.tree import Search, Simulation
from scripts.fit_priority import targets, train
from scripts.priority_stress import RANKS, triples
from scripts.recall_trial import verify

VIEWS = json.loads(Path(__file__).with_name("priority_views.json").read_text())


def case(key):
    d = VIEWS[key]
    v = reconstruct([0] * 30 + d["own"], 0, d["events"][0][0], d["events"])
    return v, tuple(d["old"]), tuple(d["alt"])


def test_keep_top_outsider_and_total():
    table = {m: 1.0 / m for m in range(1, 7)}
    top = Search.shortlist(None, table)
    assert top == [1, 2, 3]
    before = table.copy()
    assert priority.reserve(table, top, 2, 6, None) == [2, 6, 1]
    assert table == before
    assert priority.reserve(table, top, 1, 2, 0.5) == [1, 2, 3]
    assert table[1] == table[2] == 0.75
    assert priority.reserve(table, top, 4, 5, 1) == [4, 5, 1]
    assert table[5] == pytest.approx(0.95 * (before[4] + before[5]))
    assert sum(table.values()) == pytest.approx(sum(before.values()))


@pytest.mark.parametrize("alt", [4, 5])
def test_filters_not_reopened(alt):
    table = {1: 3, 2: 2, 3: 1, 4: 0}
    before = table.copy()
    assert priority.reserve(table, [1, 2, 3], 1, alt, 0.8) == [1, 2, 3]
    assert table == before


def test_targets_count_only_one_reply():
    # Platoon, commander, bomb, or a recapture by an equal officer.
    a = torch.tensor(
        [[0, 0, 0, 1, 30, 31, 7, 1, x, y] for x, y in [(2, 0), (9, 0), (10, 0), (2, 7)]]
    )
    b = a.clone()
    b[:, 4] = 32
    b[:, 6] = 3
    c = torch.arange(11)
    # Against a commander, either attack exposes the other officer next.
    assert targets(a, b, c).tolist() == [0, 0, 4, -3]
    b[:, 4] = 36
    assert targets(a, b, c)[1] == -3
    b[:, 4] = 32
    a[:, 4] = 36  # senior stays sheltered in camp
    assert targets(a, b, c)[1] == 7
    assert torch.equal(targets(a, b, c), -targets(b, a, c))
    b[:, 5] = 29
    with pytest.raises(ValueError):
        targets(a, b, c)


def test_symmetric_comparison():
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(105)
        a, b = torch.rand(2, 6, WIDTH)
        m = Priority()
        m.load_state_dict(train(a, b, torch.tensor([1.0, 0.0, -1.0] * 2), 105))
        p, x = infer([m], a, b)
        q, y = infer([m], b, a)
        torch.testing.assert_close(p, q.flip(1))
        torch.testing.assert_close(x, -y)
        torch.testing.assert_close(p.sum(1), torch.ones(len(p)))


def test_reject_unmasked():
    v, old, _ = case("9")
    b = list(v.board)
    b[old[1]] = -9
    u = replace(v, board=tuple(b))
    with pytest.raises(ValueError, match="unmasked"):
        priority.compare(None, None, u, old)
    with pytest.raises(ValueError, match="unmasked"):
        priority.decide(None, None, u, True)


@pytest.mark.parametrize("key", ["9", "15"])
def test_counterfactual_siblings(key):
    v, old, _ = case(key)
    groups = triples(v, old[1])
    assert len(groups) == 2
    assert len({tuple(b) for group in groups for b in group}) == 6
    for group in groups:
        for rank, b in zip(RANKS, group, strict=True):
            s = Simulation(b, v.history)
            assert s.decision() == v
            assert s.game.get_global_state()[0][old[1]] == -rank
            assert sum(x != y for x, y in zip(b, group[0], strict=True)) == (
                0 if rank == 2 else 2
            )


@pytest.mark.parametrize("key", VIEWS)
def test_root_isolation_and_veto(monkeypatch, key):
    path = Path("experiments/061.pt")
    if not path.exists():
        path = Path("junqi/web/tactic061.pt")
    if not path.exists():
        pytest.skip("requires 061")
    v, old, alt = case(key)
    torch.set_num_threads(1)
    actor = load_actor(path)

    def fixed(nets, a, b):
        return torch.tensor([[0.05, 0.0, 0.95]] * len(a)), torch.ones(len(a))

    monkeypatch.setattr(priority, "infer", fixed)
    normal = actor.search.shortlist
    policy = partial(priority.decide, actor, None)
    assert policy(v, True) == (old, None)
    result = policy(v, False)
    ref, (proposal, moves, cuts) = result
    assert ref == old and proposal.move == alt
    assert cuts and not cuts[0][0]
    if key == "238":
        assert proposal.warning.reason == "take"
        assert moves["guarded"] == old
    else:
        assert not proposal.warning
        assert moves["even"] == moves["slot"] == old
        assert moves["learned"] == moves["guarded"] == alt
    verify(v, False, result, policy=policy)
    assert actor.search.shortlist is normal
    assert policy(v, True) == (old, None)
