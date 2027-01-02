"""The same move, plan and reason must survive changes invisible to the observer."""

import json
from pathlib import Path
from random import Random
from types import SimpleNamespace

import pytest
import torch

from junqi import challenge191
from junqi.envs.game import deal, private_setup, reconstruct, rotate
from junqi.models.flag_signal import draws
from junqi.search import advantage, horizon
from junqi.search import root_choice as rc
from junqi.search.reflection import action, flip, reflected
from scripts.branch_audit import unchanged
from scripts.paired200 import SEED, STYLES

ROOT = Path(__file__).resolve().parents[1]


def setup_case():
    rng = Random(SEED)
    b = [deal(rng, "test", s, t) for s in STYLES for t in STYLES][25]
    h = json.loads(Path(__file__).with_name("consensus201.json").read_text())
    return b, h


@pytest.fixture(scope="module")
def engine():
    if not all((ROOT / name).is_file() for name in challenge191.FILES):
        pytest.skip("requires frozen weights")
    torch.set_num_threads(1)
    return rc.Player(challenge191.load()[1].player)


@pytest.mark.parametrize("mirror", [False, True])
def test_two_vetoes_on_the_same_move(engine, mirror, monkeypatch):
    b, h = setup_case()
    if mirror:
        b, h = flip(b), list(map(list, reflected(h)))
    old, new = map(action if mirror else tuple, ((24, 14), (24, 9)))
    own = private_setup(b, 0)
    v = reconstruct(own, 0, 1, h)
    args = own, 0, 1, h, None
    seen = []

    def watch(module):
        original = module.reconsider

        def capture(*a, **kw):
            result = original(*a, **kw)
            if a[1] == v:
                seen.append((module, v.actions[result.index(max(result))]))
            return result

        monkeypatch.setattr(module, "reconsider", capture)

    watch(advantage)
    watch(horizon)
    neutral, info = engine._ask(v, args, 1)
    assert seen == [(advantage, new if mirror else old), (horizon, old)]
    assert neutral[0] == old and info[0].prior == new and info[0].search == old
    assert info[0].search_q > info[0].prior_q + 0.38
    assert engine._request.get() is None
    assert engine.base.step(*args) == neutral
    armies = [b, *draws(v, 2, 20152)]
    assert len({tuple(board) for board in armies}) == 3
    for board in armies:
        for setup, s, f, events in unchanged(v, board, 1, h):
            a, z, r = engine.compare(setup, s, f, events)
            assert a == (rotate(old, s), neutral[1])
            assert z == (rotate(new, s), neutral[1])
            assert r.reinforced and r.prior == new and r.search == old


def sample():
    a, b, c = (30, 25), (31, 32), (33, 32)
    return (
        SimpleNamespace(actions=(a, b, c)),
        [0.55, 0.35, 0.1],
        [0.45, 0.35, 0.2],
        {a: 5, b: 4, c: 2},
        {a: 0.4, b: 0.8, c: 0.3},
    )


def test_weight_change_is_local_and_reversible():
    v, raw, guard, w, q = sample()
    r = rc.reversal(v, raw, guard, w, q)
    assert (r.prior, r.search) == v.actions[:2]
    assert r.probability == 0.55 and r.alternative == 0.35
    assert r.after > r.before
    assert w[r.prior] == 5 and q[r.prior] == 0.4
    assert not rc.reversal(v, raw, guard, w, dict.fromkeys(q, 0.5))


@pytest.mark.parametrize(
    "rank,values",
    [
        (1, [0.39, 0.32, 0.29]),
        (1, [0.45, 0.45, 0.1]),
        (2, [0.45, 0.45, 0.1]),
        (2, [0.30, 0.60, 0.1]),
        (3, [4, 4, 2]),
        (3, [4, 5, 2]),
    ],
)
def test_no_weak_or_ambiguous_favorite(rank, values):
    data = list(sample())
    data[rank] = (
        values if rank != 3 else dict(zip(data[0].actions, values, strict=True))
    )
    assert not rc.reversal(*data)


def test_no_leakage_across_calls(engine, monkeypatch):
    b, h = setup_case()
    own = private_setup(b, 0)
    args = own, 0, 1, h, None
    v = reconstruct(own, 0, 1, h)
    with pytest.raises(ValueError):
        rc.Player(engine.base)

    def fail(*args):
        assert engine._request.get()[0] == v
        raise RuntimeError("intentional")

    monkeypatch.setattr(engine.base, "step", fail)
    with pytest.raises(RuntimeError, match="intentional"):
        engine._ask(v, args, 2)
    assert engine._request.get() is None


@pytest.mark.parametrize(
    "case", ["early", "prior_plan", "new_plan", "revised", "third", "unsafe", "direct"]
)
def test_plan_and_safety_checks(engine, monkeypatch, case):
    b, h = setup_case()
    args = private_setup(b, 0), 0, 1, h[:23] if case == "early" else h
    state = rc.State()
    plan = rc.State(base=object())
    old, new = (24, 14), (24, 9)
    sample_r = rc.Reversal(new, old, 0.55, 0.3, 0.5, 0.8, 0.4, 0.8)
    modes = []

    def ask(v, args, mode):
        modes.append(mode)
        if not mode:
            return (old, state), [sample_r] * (2 if case == "revised" else 1)
        return (
            (24, 23) if case == "third" else new,
            plan if case == "new_plan" else state,
        ), [sample_r]

    monkeypatch.setattr(engine.base, "step", lambda *a: (old, state))
    monkeypatch.setattr(engine, "_ask", ask)
    monkeypatch.setattr(rc, "permit", lambda *a: case != "unsafe")
    prev, out, r = engine.compare(*args, plan if case == "prior_plan" else state)
    if case == "direct":
        assert out == (new, state) and r == sample_r
    else:
        assert prev == out == (old, state) and r is None
    if case in ("early", "prior_plan"):
        assert not modes
    assert 2 not in modes
