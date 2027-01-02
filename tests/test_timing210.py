"""Route geometry, paired targets and decision robustness on public prefixes."""

import json
import os
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from junqi import challenge191
from junqi.envs.game import BASES, CAMPS
from junqi.models import pace210 as pace
from junqi.models.finisher import distance
from junqi.models.flag_signal import draws
from junqi.search import timing210 as p
from junqi.search.guard import entrances
from junqi.search.opening_vote import mirror
from scripts import archive210, duel210, effect210, fit210, table210
from scripts.branch_audit import unchanged
from scripts.fresh198 import player
from scripts.worlds208 import example

ROOT = Path(__file__).resolve().parents[1]
POSITIVE = json.loads(Path(__file__).with_name("timing210.json").read_text())
SLIPS = json.loads(Path(__file__).with_name("slips209.json").read_text())


@pytest.fixture(scope="module")
def base():
    if not all((ROOT / name).is_file() for name in challenge191.FILES):
        pytest.skip("needs frozen 191")
    torch.set_num_threads(1)
    return player()


@pytest.fixture(scope="module")
def nets():
    a, b = os.environ.get("JUNQI_DELTA209"), os.environ.get("JUNQI_RACE210")
    if not a or not b:
        pytest.skip("needs 209 and 210 trained weights")
    return duel210.weights(Path(a), Path(b))


@pytest.mark.parametrize("flag", sorted(BASES))
def test_empty_routes_match_engine(flag):
    graph = pace.edges((False,) * 60)
    levels = pace.reach(graph, np.ones((10, 60)), flag)
    assert all(z.shape == (10, 60) for z in levels)
    for r in (1, 2, 9, 10):
        d = distance(flag, r == 1)
        best = np.maximum.reduce(levels)[r - 1]
        for i in range(60):
            expected = pace.DISCOUNT ** (d[i] - 1) if 1 <= d[i] <= 4 else 0
            assert best[i] == pytest.approx(expected)
        assert {i for i, val in enumerate(best) if val == 1} == entrances(flag)


def test_occupied_camps_and_rail_blocking():
    occupied = tuple(i in CAMPS or i == 15 for i in range(60))
    for idx, (starts, cells) in enumerate(pace.edges(occupied)):
        assert not CAMPS.intersection(cells)
        for i in BASES:
            assert list(cells[starts[i] : starts[i] + 1]) == [60]
        if idx == 1:
            destinations = cells[starts[5] : starts[6]]
            assert 15 in destinations and 20 not in destinations


def test_engineer_is_only_survivor_against_mine_screen():
    b = [0] * 60
    b[1] = -12
    b[58] = 12
    b[11] = 1
    rows = {1: {12: 1.0}}
    for i in entrances(1):
        b[i] = -13
        rows[i] = {11: 1.0}
    initial = pace.describe(b, rows)
    assert initial[0] == 0 and initial[1] == pace.DISCOUNT
    b[11] = 9
    assert not pace.describe(b, rows).any()
    b[11] = 10
    assert not pace.describe(b, rows).any()
    rows[6] = {11: 0.6, 5: 0.4}
    b[11] = 9
    assert pace.describe(b, rows)[1] == pytest.approx(pace.DISCOUNT * 0.4)


def test_combat_averaging_removes_or_conditions_survivor():
    b = [0] * 60
    b[32], b[37] = 4, -13
    rows = {37: {1: 0.3, 4: 0.2, 5: 0.25, 6: 0.25}}
    paths = list(pace.alternatives(b, rows, (32, 37)))
    assert all(not a[32] for _, a, _ in paths)
    assert [(w, a[37], r) for w, a, r in paths] == [
        (0.3, 4, {}),
        (0.5, -13, {37: {5: 0.5, 6: 0.5}}),
        (0.2, 0, {}),
    ]
    assert b[32] == 4 and len(rows[37]) == 4
    with pytest.raises(ValueError, match="missing flag"):
        pace.describe(b, rows)


def test_gate_labels_cannot_credit_a_dead_arrival():
    army = [0] * 60
    army[1], army[58] = -12, 12
    line = [[0, 11, 6, 2], [1, 48, 53, 3], [0, 11, 6, 1], [1, 48, 53, 0], [0, 6, 1, 4]]
    assert archive210.race(army, line) == pytest.approx(1 / 12)
    assert archive210.race(army, line[:2] * 6 + line) == 0
    assert archive210.race(army, [[1, 53, 58, 4]]) == -1


def test_counterfactual_label_and_join():
    r = {
        "hit": 1,
        "paths": [[0.5, 3, 0, 22, "quiet"], [1, 0, 0, 11, "flag"]],
        "speed": [-0.5, 1],
    }
    assert table210.targets(r).tolist() == [-0.5, 0.5, 1, 0, 0, 0, -0.75]
    with pytest.raises(ValueError):
        table210.targets(r | {"speed": [float("nan"), 0]})
    with pytest.raises(ValueError, match="mismatched"):
        table210.merge([{"game": 0, "seat": 1}], [r | {"game": 0, "seat": 0}], [[]])


def test_separate_opening_groups(tmp_path):
    n = 19
    groups = np.arange(n)
    keys = np.array([[4 * i, 0] for i in range(n)])
    path = tmp_path / "tiny.npz"
    x, y = np.zeros((n, pace.WIDTH)), np.zeros((n, 7))

    def write():
        np.savez(path, x=x, y=y, synth=y, old=np.zeros(n), keys=keys, group=groups)

    write()
    _, tr, val, held = fit210.read(path)
    assert (tr.sum(), val.sum(), held.sum()) == (14, 2, 3)
    keys[-1] = (1, 1)
    write()
    with pytest.raises(ValueError, match="shared group"):
        fit210.read(path)


def test_audit_no_unexplained_change():
    k = (1, 0, 0)
    h = [[0, 25, 30, 0, -1, -1]]
    job = (k, None, 0, h, 1.0)
    out = {"score": 1.0, "ran": False}
    record = {"key": list(k), "base": 1.0, "offers": [], **dict.fromkeys(p.MODES, out)}
    assert effect210.lines(job, record, {})["route"] == h
    for value in (
        {"ran": True},
        {"score": 0},
        {"tail": h},
        {"profiles": 2},
        {"ply": 1},
    ):
        with pytest.raises(ValueError):
            effect210.lines(job, record | {"route": out | value}, {})
    off = p.Forecast((25, 20), False, 0.04, 0.02, False, False)
    bogus = {"offers": [{"ply": 1, **asdict(off)}]}
    with pytest.raises(ValueError, match="bad control"):
        effect210.lines(job, record | bogus, {})


def test_bootstrap_resamples_whole_board():
    rows = {(i, j): [i, i, 1 - i, 0.5] for i in range(2) for j in range(2)}
    result = effect210.statistics({1: rows})
    assert result["route-base"] == [2, 2, 0, 0, 0, 0]
    del rows[1, 1]
    with pytest.raises(ValueError, match="missing"):
        effect210.statistics({1: rows})


def test_opportunity_thresholds():
    d = p.Forecast((11, 6), True, 0.025, 0.0, False, False)
    assert d.use("prior") and not d.use("route") and not d.use("filtered")
    assert replace(d, backed=True).use("filtered")
    assert replace(d, route=0.025).use("filtered")
    assert replace(d, route=0.05).use("route")
    assert not replace(d, route=1, protected=True).use("route")
    assert not replace(d, prior=0, route=1).use("filtered")
    with pytest.raises(ValueError):
        d.qualifies("missing")


def test_nonfinite_predictions_and_unknown_guard(monkeypatch, base):
    v, old, _, _ = example(POSITIVE[0])

    def predict(a, b):
        monkeypatch.setattr(
            p.delta209, "predict", lambda n, x: torch.tensor([a if n == 1 else b])
        )
        return p.assess(base.actor, (1, 2), v, old)

    assert predict(0.1, 0.1) is not None
    assert predict(0.1, float("nan")) is None
    assert predict(float("nan"), 0.1) is None
    monkeypatch.setattr(p.mine_guard, "coverage_status", lambda *a: None)
    assert predict(0.1, 0.1) is None


def test_protect_plan_and_spend_first_veto(monkeypatch, base):
    row = SLIPS[0]
    v, old, f, h = example(row)
    args = [0] * 30 + row["own"], 0, f, h
    test = SimpleNamespace(actor=base.actor, step=lambda *args: (old, p.State()))
    offer = p.Forecast(tuple(row["new"]), False, 0.05, 0.02, False, False)
    monkeypatch.setattr(p, "assess", lambda *args: offer)
    ai = p.Player(test, None, "filtered")
    assert ai.step(*args, p.State(base=object())) == (old, p.State())
    assert ai.record is None
    assert ai.step(*args) == (old, p.State())
    assert ai.record == (len(h), old, offer)
    offer = replace(offer, route=1)
    assert ai.step(*args) == (old, p.State())
    fresh = p.Player(test, None, "filtered")
    assert fresh.step(*args) == (
        offer.move,
        p.mine_guard.Pending(p.State(), v, offer.move, 2),
    )


@pytest.mark.parametrize("r", SLIPS)
def test_features_reject_revealed_intruder(base, r):
    v, old, _, _ = example(r)
    pair, _, _ = p.canonical(base.actor, v, old)
    b = list(pair.view.board)
    b[pair.hit[1]] = -7
    with pytest.raises(ValueError, match="unmasked"):
        pace.timing(base.actor, replace(pair, view=replace(pair.view, board=tuple(b))))
    with pytest.raises(ValueError):
        pace.timing(base.actor, replace(pair, quiet=pair.hit))


def test_no_label_inputs(base):
    r = POSITIVE[0]
    v, old, _, _ = example(r)
    pair, _, _ = p.canonical(base.actor, v, old)
    from scripts import roll209

    meta = roll209.metadata(pair)
    before = table210.features(meta)
    after = table210.features(
        meta | {"paths": [-1], "game": 7, "side": 1, "group": 8, "speed": [1, 1]}
    )
    assert np.array_equal(before, after)
    assert before.shape == (pace.WIDTH,)
    assert np.isfinite(before).all()
    assert np.array_equal(before[-24:], before[-72:-48] - before[-48:-24])


@pytest.mark.parametrize("r", POSITIVE + SLIPS)
def test_real_proposals_survive_reflection_and_substitution(base, nets, r):
    v, old, first, h = example(r)
    d = p.assess(base.actor, nets, v, old)
    assert d.move == tuple(r["new"]) and d.use("prior")
    assert d.use("filtered") == (len(h) + 1 in {16, 35, 39, 59, 185})
    assert d.use("route") == (len(h) + 1 == 39)
    assert p.assess(base.actor, nets, mirror(v), p.action(old)) == d.reflected()
    distinct = set()
    for army in draws(v, 2, 210111):
        distinct.add(tuple(army))
        for args in unchanged(v, army, first, h):
            x = p.reconstruct(*args)
            assert p.assess(base.actor, nets, x, old) == d
    assert len(distinct) == 2


@pytest.mark.parametrize("r", SLIPS)
def test_veto_restores_191_plan_both_seats(base, nets, r):
    v, old, first, h = example(r)
    for army in draws(v, 1, 210123):
        for args in unchanged(v, army, first, h):
            reference = base.step(*args)
            control = duel210.Compared(base, nets)
            raw, post = control.step(*args)
            assert p.rotate(raw, args[1]) == tuple(r["new"])
            assert (post.base, post.root) == (reference[1], v)
            ai = p.Player(base, nets, "filtered")
            assert ai.step(*args) == reference
            assert ai.record[:2] == (len(h), old)


def test_cache_isolates_observer_events_plans_and_return_objects():
    calls = []

    def step(*args):
        calls.append(1)
        return (1, 2), [len(calls)]

    cache = duel210.Cached(SimpleNamespace(actor=None, step=step))
    args = [0] * 60, 0, 1, [[1, 6, 7, 0, -1, -1]]
    returned = cache.step(*args)
    returned[1][0] = -1
    assert cache.step(*args)[1] == [1]
    assert cache.step(*args, p.State())[1] == [2]
    own, _, _, h = args
    assert cache.step(own, 1, 1, h)[1] == [3]
    assert cache.step(own, 1, 0, h)[1] == [4]
    own[58] = 12
    assert cache.step(own, 1, 0, h)[1] == [5]
    h[0][2] = 5
    assert cache.step(own, 1, 0, h)[1] == [6]


def test_skipped_opportunity_requires_a_plan(monkeypatch):
    h = [[0, 25, 30, 0, -1, -1]]
    job = ((1, 0, 0), [0] * 60, 0, h, 1.0)
    d = p.Forecast((25, 20), False, 0.04, 0.02, False, False)
    row = {m: {} for m in p.MODES}
    state = p.State(base=object())
    monkeypatch.setattr(
        effect210,
        "player",
        lambda: SimpleNamespace(step=lambda *args: ((25, 30), state)),
    )
    effect210.check_skipped(job, row, {0: d})
    state = p.State()
    with pytest.raises(ValueError, match="skipped"):
        effect210.check_skipped(job, row, {0: d})


GIFT = json.loads(Path(__file__).with_name("diversion210.json").read_text())


@pytest.mark.parametrize(("row", "answer"), [(GIFT, (8,)), (POSITIVE[3], ())])
def test_diversion_looks_at_the_actual_next_move(base, nets, row, answer):
    from junqi.search import gift210 as g

    v, old, f, h = example(row)
    move = tuple(row["new"])
    cached = duel210.Cached(base)
    assert g.captures(cached.actor, v, old, move) == ((8,) if answer else (11,))
    assert g.refutations(cached, v, old, move, None) == answer
    assert g.refutations(
        cached, mirror(v), p.action(old), p.action(move), None
    ) == tuple(map(g.square, answer))
    colors = set()
    for army in draws(v, 2, 210111):
        colors.add(tuple(army))
        for args in unchanged(v, army, f, h):
            agent = g.Player(cached, nets)
            m, state = agent.step(*args)
            assert agent.trial.record[:2] == (len(h), old)
            assert agent.veto == answer
            if answer:
                assert (m, state) == cached.step(*args)
            else:
                assert p.rotate(m, args[1]) == move and state.move == move
    assert len(colors) == 2


def test_exclude_repositioning_of_same_officer_and_malformed_moves():
    from junqi.search import gift210 as g

    v, old, _, _ = example(SLIPS[1])
    assert not g.captures(None, v, tuple(SLIPS[1]["new"]), old)
    with pytest.raises(ValueError, match="illegal"):
        g.captures(None, v, old, (1, -1))
    with pytest.raises(ValueError, match="active plan"):
        g.refutations(None, v, old, old, p.State(base=object()))
