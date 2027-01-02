"""Verify rotations, horizontal reflection, private prefixes and per-game plans."""

import json
from dataclasses import replace
from pathlib import Path
from random import Random

import numpy as np
import pytest
import torch
from junqi._engine import Game

from junqi import challenge191
from junqi.envs.game import deal, private_setup, reconstruct, rotate
from junqi.models import axis_value as av
from junqi.models.flag_signal import draws, public
from junqi.search import axis, relay_guard
from junqi.search.reflection import action, flip, reflected
from scripts import drill200, fresh199, observed200, paired200, relay_audit, report200
from scripts.branch_audit import unchanged
from scripts.fresh198 import games, player

ROOT = Path(__file__).resolve().parents[1]
MODEL = av.Score(**json.loads((ROOT / "configs/axis200.json").read_text()))


@pytest.fixture(scope="module")
def base():
    if not all((ROOT / name).is_file() for name in challenge191.FILES):
        pytest.skip("requires frozen weights")
    torch.set_num_threads(1)
    return player()


def fixture(n):
    row = json.loads(Path(__file__).with_name("relay199.json").read_text())[str(n)]
    _, _, b, f = list(fresh199.openings())[n - 1]
    b, f, h = games.orient(b, f, row["events"][:-1], row["seat"])
    return b, f, h


class Script:
    def __init__(self):
        self.calls = []

    def step(self, own, s, f, h, pending=None):
        assert s == 0 and not any(own[:30])
        v = reconstruct(own, s, f, h)
        self.calls.append((v, pending))
        return v.actions[0], len(h)


@pytest.mark.parametrize("n", [3, 24, 27, 34])
@pytest.mark.parametrize("select", [axis.right, axis.left, MODEL])
def test_swap_ownership_and_revealed_flags(n, select):
    b, f, h = fixture(n)
    v = reconstruct(private_setup(b, 0), 0, f, h)
    assert -12 in v.board or any(max(e[4:]) >= 0 for e in h)
    engine = Script()
    orient = axis.Player(engine, select)
    observed = []
    for own, s, t, raw in unchanged(v, b, f, h):
        for rev in (False, True):
            m, plan = (
                orient.step(flip(own), s, t, reflected(raw))
                if rev
                else orient.step(own, s, t, raw)
            )
            observed.append(
                (rotate(action(m) if rev else m, s), plan, engine.calls[-1])
            )
            assert observed[-1][0] in v.actions
    assert observed == observed[:1] * 4
    internal = observed[0][1]
    assert internal.first == f
    assert internal.prefix == tuple(
        map(tuple, reflected(h) if select(b[30:], f) else h)
    )


def test_plan_cannot_be_transplanted():
    board = deal(Random(46), "test")
    own = private_setup(board, 0)
    engine = Script()
    p = axis.Player(engine)
    m, s = p.step(own, 0, 0, [])
    g = Game(board, 0)
    h = [g.step(m)]
    h.append(g.step(g.get_legal_actions()[0]))
    p.step(own, 0, 0, h, s)
    assert engine.calls[-1][1] == 0
    for bad in (
        replace(s, first=1),
        replace(s, setup=flip(s.setup)),
        replace(s, move=(0, 1)),
        replace(s, prefix=((1,),)),
        object(),
    ):
        with pytest.raises(ValueError, match="unrelated"):
            p.step(own, 0, 0, h, bad)
    with pytest.raises(ValueError, match="not our turn"):
        p.step(own, 0, 0, h[:1])
    with pytest.raises(ValueError, match="private"):
        p.step(board, 0, 0, [])
    with pytest.raises(ValueError, match="flag"):
        p.step([0] * 60, 0, 0, [])


def test_guard_and_two_real_continuations_remain_reflection_equivalent(base):
    v, _ = relay_audit.fixture()
    prefix = public(v)
    f = prefix[0][0]
    select = axis.left
    p = axis.Player(base, select)
    expected = None
    for b in draws(v, 2, 20011):
        g = Game(b, f)
        h = [g.step(tuple(e[1:3])) for e in prefix]
        states = [None] * 4
        for t in range(3):
            results = []
            w = reconstruct(private_setup(b, 0), 0, f, h)
            for own, s, first, events in unchanged(w, b, f, h):
                for rev in (False, True):
                    if rev:
                        own2, events2 = flip(own), reflected(events)
                    else:
                        own2, events2 = own, events
                    a, z = p.step(own2, s, first, events2, states[len(results)])
                    states[len(results)] = z
                    results.append((rotate(action(a) if rev else a, s), z))
            assert results == results[:1] * 4
            m, plan = results[0]
            if not t:
                assert m == (21, 17) and isinstance(plan.inner, relay_guard.Cover)
                expected = expected or plan
                assert expected == plan
            h.append(g.step(m))
            if t < 2:
                assert not g.is_terminal()
                h.append(g.step(g.get_legal_actions()[0]))
                assert not g.is_terminal()


def test_score_orientation_and_game_exchange():
    rng = Random(200)
    samples = []
    for i in range(12):
        b = deal(rng, "train")
        a, t = b[30:], games.flip(b)[30:]
        samples.append((a, t, i % 2, (i % 3) / 2))
        assert av.features(a) == tuple(-x for x in av.features(flip(a)))
        assert MODEL.value(a, i % 2) == -MODEL.value(flip(a), i % 2)
        assert MODEL(a, i % 2) != MODEL(flip(a), i % 2)
    x = av.fit(samples)
    y = av.fit([(b, a, 1 - f, 1 - z) for a, b, f, z in samples])
    assert np.allclose(x.common, y.common) and np.allclose(x.initiative, y.initiative)
    neutral = av.fit([(a, b, f, 0.5) for a, b, f, _ in samples])
    assert neutral(a, 0) == axis.right(a, 0)
    with pytest.raises(ValueError):
        av.fit([])
    with pytest.raises(ValueError):
        av.features([0] * 30)
    with pytest.raises(ValueError):
        av.Score((float("nan"),) * av.WIDTH, MODEL.common)


def test_pick_only_from_own_setup():
    h = deal(Random(191), "dev")[30:]
    c = report200.pick(1, 2, h, 1, MODEL)
    other = report200.pick(2, 1, flip(h), 1, MODEL)
    assert c["right"] == other["right"] and c["learned"] == other["learned"]
    assert c["left"] != c["right"] and c["learned"] != c["other"]
    assert not (report200.interval([1, -1] * 36) != 0).any()
    with pytest.raises(ValueError):
        report200.interval([1])
    with pytest.raises(ValueError):
        report200.pick(1, 2, h, 1, axis.native)


def test_drill_with_second_player_and_no_visible_flag_identity(base):
    b, f, h = fixture(24)
    v = reconstruct(private_setup(b, 0), 0, f, h[:15])
    assert f == 1
    other = next(draws(v, 1, 20037))
    left, right = drill200.check_root(b, other, h[:15], f)
    assert left in v.actions and right in v.actions
    assert right == (10, 11)


def test_incomplete_or_wrong_comparisons(monkeypatch, tmp_path):
    b, f, h = fixture(24)
    p = tmp_path / "file"
    p.write_text("")
    monkeypatch.setattr(paired200, "schedule", lambda: [((0, f, False), b)])
    with pytest.raises(ValueError):
        list(paired200.read(p))
    p.write_text(json.dumps({"key": [0, f, True], "events": h, "score": 0}))
    with pytest.raises(ValueError, match="unexpected"):
        list(paired200.read(p))
    with pytest.raises(ValueError, match="wrong move"):
        drill200.verify(b, h, (10, 11), {"tail": [], "score": 0})
    row = {"key": [0, 0, False], "events": h}
    monkeypatch.setattr(paired200, "read", lambda file: [((0, 0, False), b, row)])
    with pytest.raises(ValueError, match="mispaired"):
        list(report200.paired(p, MODEL))


def test_private_diagnostics_do_not_export_the_prefix():
    b, f, h = fixture(24)
    own = private_setup(b, 0)
    result = observed200.decisions(Script(), MODEL, own, f, h[:15])
    assert set(result) == {"left", "right", "learned", "native"}
    assert result["native"] == result["right"]
    with pytest.raises(ValueError, match="incomplete"):
        observed200.observe(b, f, h[:3], Script(), MODEL)
    with pytest.raises(ValueError, match="referee"):
        observed200.observe(b, f, [h[0][:3] + [3, -1, -1]], Script(), MODEL)


@pytest.mark.parametrize(
    ("alternative", "outcome", "attacks", "expected"),
    [
        ((10, 11), 0, {(30, 45)}, "still_free"),
        ((45, 46), 0, {(30, 45)}, "spared"),
        ((45, 40), 0, {(30, 40)}, "still_free"),
        ((45, 30), 2, set(), "lost"),
        ((45, 30), 3, set(), "trade"),
    ],
)
def test_follow_the_recorded_victim(alternative, outcome, attacks, expected):
    assert (
        observed200.target_outcome(
            (10, 11), (30, 45), alternative, [0, *alternative, outcome], attacks
        )
        == expected
    )


def test_target_was_the_surviving_attacker():
    assert (
        observed200.target_outcome((12, 7), (2, 7), (14, 9), [0, 14, 9, 0], {(11, 12)})
        == "still_free"
    )
    assert (
        observed200.target_outcome((12, 7), (2, 7), (12, 11), [0, 12, 11, 0], {(2, 7)})
        == "spared"
    )


def test_any_first_difference_must_be_the_treatment(monkeypatch):
    b, _, _ = fixture(24)

    def feed(path):
        yield (0, 0, False), b, {"events": [[0, 30, 35], [1, 10, 15]]}
        yield (0, 0, True), b, {"events": [[0, 30, 35], [1, 10, 30]]}

    monkeypatch.setattr(paired200, "read", feed)
    with pytest.raises(ValueError, match="opponent"):
        list(report200.paired(None, MODEL))


def test_replay_matches_the_selected_arm_for_every_prefix():
    b, f, h = fixture(24)
    own = private_setup(b, 0)
    row = {"events": h, "key": [1, f, False]}
    report200.verify_inputs(own, f, row, axis.right)
    with pytest.raises(ValueError, match="different internal"):
        report200.verify_inputs(own, f, row, axis.left)


@pytest.mark.parametrize(
    ("index", "expected_depth", "events"),
    json.loads((ROOT / "tests/axis200.json").read_text()),
)
def test_proved_short_loss_has_a_real_replacement(index, expected_depth, events):
    from junqi._engine import extended_defence

    from junqi.search import axis_defence, intercept, rail_escape
    from junqi.search.rescue import Defence

    (_, f, _), b = paired200.schedule()[index]
    checked = []
    for mirror in (False, True):
        army = flip(b) if mirror else b
        game = Game(army, f)
        h = reflected(events) if mirror else events
        for e in h:
            assert game.step(tuple(e[1:3])) == e
        v = reconstruct(private_setup(army, 0), 0, f, h[:-1])
        old = tuple(h[-1][1:3])
        assert bool(rail_escape.escapes(v, old)) == (expected_depth == 2)
        d, depth, safe = axis_defence.options(v, old)
        assert isinstance(d, Defence)
        assert depth == expected_depth and old not in safe
        assert extended_defence(v.board, d.masks, v.quiet, old, depth, False, 100000)
        assert safe == intercept.holds(d, v.actions, depth)
        checked.append({action(m) if mirror else m for m in safe})
    assert checked[0] == checked[1] and checked[0]


def test_no_veto_for_search_failure_or_live_plan(monkeypatch):
    from junqi.search import axis_defence
    from junqi.search.advance140 import State

    b, f, h = fixture(24)
    own = private_setup(b, 0)
    v = reconstruct(own, 0, f, h)
    monkeypatch.setattr(axis_defence, "extended_defence", lambda *a: False)
    assert axis_defence.options(v, (49, 24)) is None
    with pytest.raises(ValueError, match="illegal"):
        axis_defence.options(v, (49, 49))
    with pytest.raises(ValueError, match="unmasked"):
        axis_defence.options(replace(v, board=tuple(b)), (49, 24))

    class Base:
        actor = None

        def step(self, *args):
            return (49, 24), State()

    def unexpected(*a):
        raise AssertionError("overrode continuation")

    monkeypatch.setattr(axis_defence, "options", unexpected)
    assert axis_defence.Player(Base()).step(own, 0, f, h, State(base=object())) == (
        (49, 24),
        State(),
    )


def test_reject_changed_score_on_unedited_branch(tmp_path, monkeypatch):
    from scripts import rescue200

    p = tmp_path / "audit"
    p.write_text('{"key":[1,0,false],"changes":[],"score":1}')
    monkeypatch.setattr(
        paired200, "read", lambda source: [((1, 0, False), None, {"score": 0})]
    )
    with pytest.raises(ValueError, match="changed score"):
        rescue200.summary(None, p)
