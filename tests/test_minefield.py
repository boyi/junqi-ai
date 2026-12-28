"""Check public inference independently of the hidden referee and tournament."""

import json
from pathlib import Path
from random import Random

import pytest
from junqi._engine import Game
from test_clearance import position
from test_rescue import view

from junqi.envs.game import bucket
from junqi.search.evidence import ORIGINS, Evidence
from junqi.search.guard import Guard
from junqi.search.joint import LAYOUTS, restrict
from junqi.search.minefield import COVER, blend, field, relevant, weights
from junqi.search.sampling import match
from scripts.fit_minefield import fit
from scripts.safe_pairs import scattered_board

WEB = Path(__file__).parents[1] / "junqi/web"
MANIFEST = WEB / "field040.json"
PRIOR = weights(json.loads(MANIFEST.read_text())["weights"])


def test_train_only_prior():
    assert fit() == json.loads(MANIFEST.read_text())
    assert sum(PRIOR[n] for n in COVER) == pytest.approx(1)
    for value in ([1], [0] * 4, [float("nan")] * 4, [1, 1, 1, 2]):
        with pytest.raises(ValueError):
            weights(value)


def test_global_matching_and_dead_mine():
    ev = Evidence([])
    # Both singleton officers must be used up elsewhere.
    ev.options[10] = ev.options[12] = frozenset({8, 9})
    ev.options[0] = frozenset({8, 9, 11})
    expected = []
    for layout, n in zip(LAYOUTS, COVER, strict=True):
        try:
            match(restrict(ev.options, layout), ORIGINS)
        except ValueError:
            continue
        expected.append((layout, PRIOR[n]))
    total = sum(p for _, p in expected)
    for i, (mine, flag) in enumerate(field(ev, PRIOR)):
        assert mine == pytest.approx(sum(p for a, p in expected if i in a[1:]) / total)
        assert flag == pytest.approx(sum(p for a, p in expected if i == a[0]) / total)
    assert field(ev, PRIOR)[0] == (1, 0)
    ev = Evidence([(0, 11, 6, 1, 1, -1, -1)])
    assert 6 not in ev.at and field(ev, PRIOR)[6] == (1, 0)
    assert sum(m for m, _ in field(ev, PRIOR)) == pytest.approx(3)
    assert sum(f for _, f in field(ev, PRIOR)) == pytest.approx(1)


def test_reflection_and_network_conditionals():
    left, right = [Evidence(position(m)[0].history) for m in (False, True)]
    for i, row in enumerate(field(left, PRIOR)):
        assert row == pytest.approx(field(right, PRIOR)[i + 4 - 2 * (i % 5)])
    raw = [[1 / 12] * 12 for _ in ORIGINS]
    raw[0] = [0.0] * 10 + [1.0, 0.0]
    raw[2] = [0.5, 0.25] + [0.0] * 8 + [0.25, 0.0]
    output = blend(Evidence([]), raw, PRIOR, 0.6)
    assert output[0] == raw[0] and output[10:] == raw[10:]
    assert output[2][0] == 2 * output[2][1]
    assert output[2][10] > raw[2][10]
    assert all(sum(row) == pytest.approx(1) for row in output)


def test_scatter_after_transform_and_split():
    rng = Random(331)
    counts = set()
    for _ in range(24):
        board = scattered_board(rng, "reserve", "screen")
        Game(board, 0)
        for half in (board[30:], [-x for x in board[:30][::-1]]):
            assert bucket(half) == 9
            f = half.index(12)
            counts.add(sum(half[i] == 11 for i in [f - 1, f + 1, f - 5]))
            assert half[54 - f] not in (1, 8, 9, 11)
    assert counts == {0, 1, 2}


def example(key, side):
    case = json.loads(Path(__file__).with_name("minefield_cases.json").read_text())[key]
    return view(case, side)


def test_recheck_a_replacement_without_weakening_earlier_defence():
    from junqi.search.rescue import Defence, defend

    v = example("third", 0)
    assert v == example("third", 1)
    proof = Defence(v)
    start, old, safer = (12, 7), (53, 52), (53, 51)
    two = proof.check(v.actions, 2, True)
    assert two == {(48, 52), old, safer}
    assert proof.check([old], 3, False) == {old}
    assert proof.check(v.actions, 3, True) == {safer}
    prior = [float(m == start) + 0.1 * float(m == old) for m in v.actions]
    for extend, expected in [(False, old), (True, safer)]:
        dist = defend(v, proof.guard, prior, prior, extend=extend)
        assert v.actions[dist.index(max(dist))] == expected


@pytest.mark.parametrize("key", ["win", "cost"])
def test_masked_public_prefix_and_gate(key):
    v = example(key, 0)
    assert v == example(key, 1)
    ev = Evidence(v.history)
    guard = Guard(v, ev)
    assert relevant(v, guard)
    assert field(ev, PRIOR)[6][0] == pytest.approx(0.45055810743)
    guard.danger = {5}
    assert not relevant(v, guard)


def test_frozen_policy_forks_include_a_regression(tmp_path):
    from junqi.models.policy import load_actor
    from scripts.build_verified import build
    from scripts.check_draws import choose
    from scripts.safe_replay import invariant

    source = WEB / "tactic016.pt"
    if not source.exists():
        pytest.skip("optional 016 weights")
    args = {"committed": True, "material": WEB / "exchange037.json"}
    path = tmp_path / "model.pt"
    with pytest.raises(ValueError, match="minefield"):
        build(source, path, **args, minefield=MANIFEST)
    build(source, path, **args, counter=1.0)
    base = load_actor(path)
    build(source, path, **args, counter=1.0, minefield=MANIFEST)
    actor = load_actor(path)
    assert base.search.field is None and actor.search.field == PRIOR
    for key, trial in [("win", (5, 10)), ("cost", (32, 27))]:
        v = example(key, 1)
        assert choose(base, v) == (5, 6)
        dist = invariant(actor, v, Random(159))
        assert v.actions[dist.index(max(dist))] == trial

    build(source, path, **args, counter=1.0, extend=True)
    extended = load_actor(path)
    v = example("third", 0)
    assert choose(base, v) == (53, 52)
    assert extended.search.field is None
    dist = invariant(extended, v, Random(485))
    assert v.actions[dist.index(max(dist))] == (53, 51)


def test_forecast_requires_neither_current_action_nor_outcome():
    import torch

    from junqi.envs.game import Memory
    from junqi.search.sampling import opening
    from scripts.field_scores import first

    v = example("win", 0)
    mem = Memory(opening(v), 0, v.history[0][0])
    for e in v.history:
        mem.push([*e[:4], *e[5:]])
    assert mem.decision() == v

    class Search:
        field, share = PRIOR, 0.6

        def distribution(self, ev, history):
            assert history == v.history
            return torch.full((len(ORIGINS), 12), 1 / 12)

    # An unreadable current event stands in for any future continuation.
    ply, scores = first(Search(), mem, [None])
    assert ply == 1 and any(j == 6 and p > raw for j, raw, p in scores)
    assert mem.decision() == v
