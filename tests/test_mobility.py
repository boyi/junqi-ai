"""Cross-check 043's masked root adjustment against independent referee steps."""

import json
from pathlib import Path
from random import Random

import pytest
from junqi._engine import Game, mobility_changes, mobility_features, moves
from test_counter import after, board, masked
from test_probe import CASES, paired, view
from test_reply import reply_case

from junqi.agents.inference import probabilities
from junqi.envs.game import BASES, CAMPS, deal
from junqi.models.policy import load_actor
from junqi.search.mobility import adjust, load
from junqi.search.tree import Simulation
from junqi.training.games import Table
from junqi.training.storage import append
from scripts.build_verified import build
from scripts.check_draws import choose
from scripts.fit_mobility import rows, train
from scripts.probe_replay import holdout
from scripts.safe_replay import invariant

WEB = Path(__file__).parents[1] / "junqi/web"
FILE = WEB / "mobility043.json"
WEIGHTS = json.loads(FILE.read_text())["weights"]


def reference(b):
    legal = [(i, j) for i, j in moves(b, 0) if j not in BASES]
    away = [(i, j) for i, j in legal if j < 30]
    active = {i for i, _ in legal if i < 30}
    return [
        len({i for i, _ in legal}),
        len({j for _, j in legal}),
        len({j for _, j in legal if b[j]}),
        len(active),
        len(active.intersection(CAMPS)),
        len({j for _, j in away}),
        len({i for i, _ in away}),
        len({j for _, j in away if j < 10}),
        len({i for i, j in away if i >= 30 and i - j >= 10}),
        len({j for i, j in away if 7 <= b[i] <= 9}),
        len({j for i, j in away if b[i] == 1}),
        len({j for _, j in away if b[j]}),
    ]


def value(b):
    red, black = reference(b), reference([-r for r in reversed(b)])
    assert mobility_features(b) == [red, black]
    return sum(
        w * x for w, x in zip(WEIGHTS, [*(-x for x in black), *red], strict=True)
    )


def test_sampled_changes_match_referee_for_all_combat_results():
    rng = Random(753)
    outcomes = set()
    for _ in range(16):
        b = board(
            {
                1: -12,
                58: 12,
                30: rng.randint(1, 10),
                25: -2,
                34: 1,
                29: -11,
                43: 8,
                44: -10,
                35: 3,
                40: -9,
                5: -8,
                37: 10,
                45: 9,
            }
        )
        worlds = [b, b.copy(), b.copy()]
        for w in worlds[1:]:
            w[5], w[25] = w[25], w[5]
        worlds[2][29], worlds[2][44] = worlds[2][44], worlds[2][29]
        v = masked(b)
        actions = [m for m in moves(v, 0) if m[1] not in BASES]
        expected = [0.0] * len(actions)
        for w in worlds:
            base = value(w)
            for k, m in enumerate(actions):
                g = Game.position(w, 0)
                outcomes.add(g.step(m)[3])
                expected[k] += (value(g.get_global_state()[0]) - base) / len(worlds)
        assert mobility_changes(v, worlds, actions, WEIGHTS) == pytest.approx(expected)
        assert mobility_changes(
            v, worlds[::-1], actions[::-1], WEIGHTS
        ) == pytest.approx(expected[::-1])
    assert outcomes == {0, 1, 2, 3}


def test_railway_in_both_directions_and_input_guards():
    w = board({1: -12, 58: 12, 5: -3, 15: 8, 40: 1, 38: 7})
    v = masked(w)
    step = (15, 11)
    started = mobility_features(w)
    opened = mobility_features(after(w, 0, step)[0])
    # The engineer already has a detour across the river. Two more
    # destinations open to it, while the opposing officer gains access.
    assert opened[0][10] == started[0][10] + 2
    assert (started[1][8], opened[1][8]) == (0, 1)
    assert opened[1][5] == 3
    for bad in (WEIGHTS[:-1], [float("nan")] * 24, [5.0] * 24):
        with pytest.raises(ValueError):
            load(bad, 1.5)
        with pytest.raises(ValueError):
            mobility_changes(v, [w], [step], bad)
    with pytest.raises(ValueError, match="scale"):
        load(WEIGHTS, float("inf"))
    with pytest.raises(ValueError):
        mobility_features(v)
    for samples, m in (
        ([], step),
        ([v], step),
        ([w], (15, 15)),
        ([w], (100, 0)),
        ([w[:40] + [0] + w[41:]], step),
    ):
        with pytest.raises(ValueError):
            mobility_changes(v, samples, [m], WEIGHTS)
    ranked = {step: 0.0, (15, 5): 1.0}
    adjust(ranked, v, [w], list(ranked), load(WEIGHTS, 1.5))
    assert ranked[step] == 0 and 0 < ranked[15, 5] < 2.12


def record(b):
    t = Table(1, b, 0, ("a", "b"))
    g = Game(b, 0)
    while not g.is_terminal():
        t.events.append(g.step(g.get_legal_actions()[0]))
    t.result = g.result()
    return t.record()


def test_mobility_training_and_holdout_do_not_overlap(tmp_path):
    rng = Random(345)
    a, b, c = [tmp_path / f"{s}.jsonl" for s in "abc"]
    rec = record(deal(rng, "train"))
    append(a, [rec])
    append(b, [record(deal(rng, "train"))])
    append(c, [record(deal(rng, "test"))])
    with pytest.raises(ValueError, match="training"):
        rows([c])
    with pytest.raises(ValueError, match="overlapping"):
        train([a], a)
    x, y, _, _ = rows([a])
    g = Game(rec["initial"], 0)
    g.step(tuple(rec["events"][0][1:3]))
    red, black = mobility_features(g.get_global_state()[0])
    assert x[0, 12:].tolist() == black + [-v for v in red]
    assert y[0] == (0, 1, 0.5)[rec["result"][0]]
    assert len(train([a], b)["weights"]) == 24


def test_frozen_policy_mirror_identity_and_escape(tmp_path):
    source = WEB / "tactic016.pt"
    if not source.exists():
        pytest.skip("optional 016 weights")
    path = tmp_path / "move.pt"
    opts = {
        "committed": True,
        "material": WEB / "exchange037.json",
        "counter": 1,
        "mobility": FILE,
    }
    with pytest.raises(ValueError, match="mobility"):
        build(source, path, **opts)
    with pytest.raises(ValueError, match="mobility"):
        build(source, path, **opts, extend=True, probe=WEB / "probe041.json")
    build(source, path, **opts, extend=True)
    actor = load_actor(path)
    for v, m in [
        (reply_case("guard"), (33, 30)),
        (view(CASES["escape"], 0), (51, 53)),
        (reply_case("exit"), (15, 5)),
    ]:
        assert choose(actor, v) == m
        assert invariant(actor, v, Random(79)) == probabilities(actor, v)
    v = reply_case("exit")
    for w in paired(v, 5, holdout):
        assert probabilities(
            actor, Simulation(w, v.history).decision()
        ) == probabilities(actor, v)
    # Preserve the camp diversion in two compatible hidden formations.
    case = json.loads(Path(__file__).with_name("mobility_case.json").read_text())
    v = view(case, 0)
    assert v == view(case, 1)
    assert choose(actor, v) == (14, 13)
    assert invariant(actor, v, Random(432)) == probabilities(actor, v)


def test_actual_new_entry_is_distinct_from_an_existing_railway():
    from scripts.mobility_audit import crossings

    def report(initial, step, reply):
        g = Game.position(initial, 0)
        events = [g.step(m) for m in (step, reply)]
        return crossings(
            {"players": ["new", "old"], "initial": initial, "events": events}
        )

    w = board({58: 12, 1: -12, 5: -9, 15: 8, 40: 7})
    totals, opened = report(w, (15, 11), (5, 40))
    assert opened == [1] and totals["new"]["senior"] == 1
    assert totals["new"]["took_piece"] == totals["new"]["landed"] == 1
    w[15], w[14] = 0, 8
    same, opened = report(w, (14, 13), (5, 40))
    assert not opened and same["new"]["crossing"] == 1
    assert not same["new"]["opened"]


def test_mobility_reranking_cannot_reenable_a_removed_action():
    w = board({1: -12, 58: 12, 5: -3, 15: 8, 40: 1})
    ranked = {(15, 11): 1.0, (15, 5): 0.0}
    adjust(ranked, masked(w), [w], list(ranked), load([4.0] * 24, 3))
    assert ranked[15, 5] == 0
    assert ranked[15, 11] <= 4.482
