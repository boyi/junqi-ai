"""On public prefixes, require symmetry, no substituted identity and a real cover."""

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from junqi._engine import extended_defence, moves

from junqi import challenge191
from junqi.envs.game import bucket, private_setup, reconstruct, rotate
from junqi.models.flag_signal import draws, public
from junqi.search import (
    army_retreat,
    mine_guard,
    rail_escape,
    relay_pair,
)
from junqi.search import relay_choice as rc
from junqi.search import vacant_gate as vg
from junqi.search.advance140 import Promise, State
from junqi.search.guard import after
from junqi.search.rescue import Defence
from scripts import audit199, forks199, fresh199, observed199, scenario199, trial199
from scripts.branch_audit import unchanged
from scripts.fresh198 import games, player
from scripts.twins198 import example


def case(number):
    r = json.loads(Path(__file__).with_name("relay199.json").read_text())[str(number)]
    _, _, b, f = list(fresh199.openings())[number - 1]
    b, f, h = games.orient(b, f, r["events"], r["seat"])
    last = h.pop()
    assert last[0] == 0
    v = reconstruct(private_setup(b, 0), 0, f, h)
    list(unchanged(v, b, f, h))
    return v, b, f, h, tuple(last[1:3])


@pytest.fixture(scope="module")
def base():
    root = Path(__file__).resolve().parents[1]
    if not all((root / name).is_file() for name in challenge191.FILES):
        pytest.skip("requires frozen weights")
    torch.set_num_threads(1)
    return player()


def test_cases_keep_whole_formations_and_mirrors_together():
    rows = list(fresh199.openings())
    assert len(rows) == 72
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        assert a[:3] == b[:3] and (a[3], b[3]) == (0, 1)
    seen = {h for _, _, b, _ in rows for h in fresh199.fresh192.check.layout(b)}
    assert len(seen) == 72
    for split, (_, n, group) in scenario199.SPLITS.items():
        cases = scenario199.schedule(split)
        assert len(cases) == n * 2
        for left, right in zip(cases[::2], cases[1::2], strict=True):
            i, ref, a, b, h = left
            assert not ref and right[:2] == (i, True)
            assert right[2] == scenario199.turn(a) and right[3] == scenario199.turn(b)
            assert a[30:] == b[30:] and a[28] == -1 and -7 <= b[28] <= -2
            assert a[10] == b[10] == (-8 if i % 2 == 0 else -4)
            assert len([x for x, y in zip(a, b, strict=True) if x != y]) == 2
            assert scenario199.prefix(b, False) == h
            assert all(
                bucket(half) == group
                for half in (a[30:], games.flip(a)[30:], games.flip(b)[30:])
            )
            halves = fresh199.fresh192.check.layout(a) | fresh199.fresh192.check.layout(
                b
            )
            assert len(halves) == 3 and not halves & seen
            seen.update(halves)


@pytest.mark.parametrize("number", [3, 24, 27, 34])
def test_reflect_visible_history_and_flag_reveals(number):
    v, b, f, _, m = case(number)
    w = rc.reflection(v)
    assert rc.reflection(w) == v
    assert rc.reflect(m) in w.actions
    assert tuple(scenario199.turn(v.board)) == w.board
    list(unchanged(w, scenario199.turn(b), f, public(w)))
    assert {rc.reflect(q) for q in v.actions} == set(w.actions)


def test_trade_needs_a_solely_trading_defence():
    v, _, _, _, old = case(24)
    d = Defence(v)
    assert old == (49, 24) and v.board[52] == 10 and d.guard.known[48] == {6, 7, 8}
    b = after(list(v.board), *old)
    assert (48, 2) in set(relay_pair.pairs(b, 28, 53))
    b[28], b[53] = 0, -1
    assert [m for m in moves(b, 0) if m[1] == 53] == [(52, 53)]
    b[52], b[53] = 0, 0
    b[48] = -6
    assert (48, 53) in moves(b, 1)
    masks = d.masks.copy()
    masks[28] = 2
    assert extended_defence(v.board, masks, v.quiet, old, 3, False, 30000)
    assert not extended_defence(v.board, d.masks, v.quiet, old, 3, False, 30000)
    assert mine_guard.holds(d, old, 2) and mine_guard.holds(d, (49, 34), 3, 30000)
    assert not vg.leading({1: 0.4, 2: 0.4, 3: 0.2})
    assert not vg.leading({1: 0.2, 2: 0.8})
    assert vg.leading({1: 0.4, 2: 0.35, 3: 0.25})


def test_require_proof_and_do_not_reuse_a_hidden_rank(monkeypatch):
    v, _, _, _, old = case(24)
    fake = SimpleNamespace(search=None)
    monkeypatch.setattr(vg, "belief", lambda *args: {28: {1: 0.4, 2: 0.35, 3: 0.25}})
    monkeypatch.setattr(vg, "extended_defence", lambda *args: False)
    assert not vg.proposal(fake, v, old)
    monkeypatch.setattr(vg, "extended_defence", lambda *args: True)
    monkeypatch.setattr(mine_guard, "holds", lambda *args: False)
    assert not vg.proposal(fake, v, old)
    b = list(v.board)
    b[28] = -1
    leaked = replace(v, board=tuple(b))
    for fn in (vg.proposal, rc.alternative):
        with pytest.raises(ValueError, match="unmasked"):
            fn(fake, leaked, old)
    with pytest.raises(ValueError, match="illegal"):
        rc.alternative(fake, v, (49, 49))


def test_trade_leaves_existing_plans_in_control():
    v, b, f, h, m = case(24)
    busy = State(promise=Promise(v, m))
    cover = vg.Cover(State(), v, m, 2)
    for before, post in ((busy, State()), (cover, State()), (None, busy)):
        fake = SimpleNamespace(actor=None, step=lambda *args, post=post: (m, post))
        for cls in (vg.Player, rc.Player, army_retreat.Player):
            assert cls(fake).step(private_setup(b, 0), 0, f, h, before) == (m, post)


def test_trade_trigger_and_real_decision_in_both_seats(base):
    v, b, f, h, m = case(24)
    assert relay_pair.proposal(base.actor, v, m) is None
    assert vg.proposal(base.actor, v, m) == ((49, 34), 28, (48,))
    p = vg.Player(base)
    expected = None
    for army in [b, *draws(v, 2, 19909)]:
        for args in unchanged(v, army, f, h):
            a, z = p.step(*args)
            assert rotate(a, args[1]) == (49, 34)
            assert isinstance(z, vg.Cover) and (z.root, z.move, z.depth) == (
                v,
                (49, 34),
                2,
            )
            if expected is not None:
                assert expected == z
            expected = z
    for number in (27, 34):
        v, _, _, _, old = case(number)
        assert vg.proposal(base.actor, v, old) is None


def test_prior_alternative_preserves_the_three_turn_proof(base):
    v, b, f, h, m = example(60)
    w = rc.reflection(v)
    d = Defence(v)
    assert rc.attacked(d, (34, 10)) and not rc.attacked(d, (44, 38))
    assert mine_guard.holds(d, (44, 38), 3, 30000)
    assert rc.alternative(base.actor, v, (34, 10)) == (44, 38)
    assert rc.alternative(base.actor, w, (30, 14)) == (40, 36)
    for args in unchanged(v, b, f, h):
        x, s = relay_pair.Player(base).step(*args)
        a, z = rc.Player(base).step(*args)
        assert rotate(x, args[1]) == (34, 10)
        assert rotate(a, args[1]) == (44, 38)
        assert z == replace(s, move=(44, 38))
    assert observed199.classify(v, (34, 10))
    assert observed199.classify(v, (44, 38)) is None
    assert observed199.cold_start(base, b, f, h, v) == m
    v, b, f, h, m = example(30)
    assert rc.alternative(base.actor, v, (23, 17)) is None


def test_other_short_losses_remain_distinct(base):
    v, b, f, h, m = case(3)
    assert rail_escape.escapes(v, m)[1] == {(46, 52), (51, 52)}
    assert not vg.proposal(base.actor, v, m)
    assert audit199.screen(
        base.actor, private_setup(b, 0), f, h + [[0, *m, 0, -1, -1]], rail=True
    )["194"] <= len(h)


def test_held_decisions_have_no_access_to_the_real_engineer(base):
    _, _, a, b, h = scenario199.schedule("dev")[2]
    choices = trial199.choices(a, b, h)
    assert [m for m, _ in choices] == [(50, 10), (34, 10), (44, 38)]
    assert choices[2][1] == replace(choices[1][1], move=(44, 38))
    with pytest.raises(ValueError):
        trial199.choices(a, scenario199.turn(b), h)


def early_position():
    _, b, f, h, _ = case(24)
    v = reconstruct(private_setup(b, 0), 0, f, h[:15])
    return v, b, f, h[:15], tuple(h[15][1:3])


def test_marshal_escape_is_a_separate_trigger(base):
    v, b, f, h, old = early_position()
    assert old == (10, 11) and v.board[45] == 8 and v.history[-1][1:3] == (31, 30)
    assert Defence(v).guard.known[30] == set(range(5, 10))
    assert army_retreat.options(base.actor, v, old) == [(45, 46)]
    assert not vg.proposal(base.actor, v, old) and not relay_pair.proposal(
        base.actor, v, old
    )
    expected = None
    for army in (b, *draws(v, 2, 19923)):
        for args in unchanged(v, army, f, h):
            a, z = army_retreat.Player(base).step(*args)
            assert rotate(a, args[1]) == (45, 46)
            assert z == army_retreat.Cover(z.base, v, (45, 46), 2)
            if expected is not None:
                assert z == expected
            expected = z


def test_retreat_respects_a_counterattack_and_unknown_identity(monkeypatch):
    v, _, _, _, old = early_position()
    actor = SimpleNamespace(search=None)
    monkeypatch.setattr(army_retreat, "belief", lambda *args: {30: {9: 0.5}})
    assert not army_retreat.options(actor, v, old)
    monkeypatch.setattr(army_retreat, "belief", lambda *args: {30: {9: 0.75}})
    assert army_retreat.options(actor, v, old) == [(45, 46)]
    assert not army_retreat.options(actor, v, (45, 46))
    assert not army_retreat.options(actor, v, (10, 5))
    assert not army_retreat.options(actor, replace(v, quiet=65), old)
    with pytest.raises(ValueError, match="illegal"):
        army_retreat.options(actor, v, (30, 45))
    bad = list(v.board)
    bad[30] = -9
    with pytest.raises(ValueError, match="unmasked"):
        army_retreat.options(actor, replace(v, board=tuple(bad)), old)
    monkeypatch.setattr(army_retreat.margin, "exposed", lambda *a, **k: 0)
    assert not army_retreat.options(actor, v, old)


def test_incomplete_or_mislabeled_diagnostics(tmp_path, monkeypatch, base):
    _, b, f, h, old = early_position()
    with pytest.raises(ValueError, match="incomplete"):
        observed199.observe(b, f, h)
    with pytest.raises(ValueError, match="referee"):
        observed199.observe(b, f, [h[0][:3] + [3, -1, -1], *h[1:]])
    with pytest.raises(ValueError, match="decisions do not reproduce"):
        trial199.verify_moves(b, h, [list(old)] * 2 + [[45, 46]])
    p = tmp_path / "record"
    p.write_text("")
    with pytest.raises(ValueError):
        forks199.summary((b, f, h, old), p)
    monkeypatch.setattr(fresh199, "schedule", lambda: [(0, ("a", "b"), b, f)])
    with pytest.raises(ValueError):
        list(fresh199.read(p))
    p.write_text(
        json.dumps(
            {"block": 1, "styles": ["a", "b"], "board": b, "first": f, "events": h}
        )
    )
    with pytest.raises(ValueError, match="wrong opening"):
        list(fresh199.read(p))


def test_report_rejects_unpaired_views(monkeypatch, tmp_path):
    _, b, f, h, _ = case(24)
    r = {"board": b, "first": f, "events": h, "score": 0}
    monkeypatch.setattr(audit199, "inputs", lambda *args: [(("198", 1, 0), r, False)])
    p = tmp_path / "mismatch"
    for candidates, message in [
        ({"198": {}}, "unpaired"),
        ({"army": {}}, "wrong evaluation"),
        ({"trade": {"plies": [], "tail": []}}, "empty intervention"),
    ]:
        p.write_text(
            json.dumps({"key": ["198", 1, 0], "score": 0, "candidates": candidates})
        )
        with pytest.raises(ValueError, match=message):
            audit199.report(None, p, None)


def test_shelter_counter_has_no_transcript_or_identities(base):
    v, b, f, h, old = early_position()
    assert observed199.shelter_counts(base, b, f, h, v, old) == {
        "commander_home": 1,
        "historical_alert": 1,
        "cold_shelter": 1,
    }
    assert not observed199.shelter_counts(base, b, f, [], v, old)
