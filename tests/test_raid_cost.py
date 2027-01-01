"""Counterexamples from the development games, with no model weights or opponent setup."""

from dataclasses import replace
from random import Random
from types import SimpleNamespace

import pytest

from junqi.challenge119 import reverse
from junqi.envs.game import rotate
from junqi.search import advance140, margin
from junqi.search import raid_cost as raid
from junqi.search.evidence import ORIGINS, Evidence
from junqi.search.sampling import Sampler, opening
from scripts import raid_eval as audit
from scripts import raid_stress as stress
from scripts.branch_audit import unchanged
from scripts.margin_rows import unpack


def sample(v):
    rng = Random(10)
    sampler = Sampler(Evidence(v.history), [[1.0] * 12 for _ in ORIGINS])
    result = []
    for _ in range(raid.DRAWS):
        b = opening(v)
        for i, x in sampler.draw(rng).items():
            b[i] = -x
        result.append(b)
    return result


def case(n):
    return next(r for r in stress.cases() if r["game"] == n)


def test_a_single_mover_cannot_add_different_flag_guesses_or_count_twice():
    b = [0] * 60
    b[1] = b[3] = -13
    b[2] = 2
    flags = {1: 65535, 3: 65535 << 16}
    p = raid.pressure(b, {}, flags)
    assert p.lead[0] == raid.Route((2, 1), 16)
    assert p.curve(True) == (16,) * 4
    b[0] = 10
    two = raid.pressure(b, {}, flags)
    assert two.lead[0] == raid.Route((0, 1), 16)
    assert two.backup[0] == p.lead[0]
    assert two.curve(True) == (32,) * 4


def test_fast_rail_detour_requires_a_live_engineer_and_cannot_enter_the_wrong_base():
    b = [0] * 60
    b[1] = b[3] = b[6] = -13
    b[54] = 1
    flags = {1: (1 << 32) - 1, 3: 0}
    p = raid.pressure(b, {(6, 1): 7}, flags)
    assert p.curve(False)[:2] == (0, 3)
    assert p.lead[1].path == (54, 6, 1)
    b[54] = 10
    assert raid.pressure(b, {(6, 10): 0}, flags).curve(True)[1] == 0
    b[54] = 0
    b[3] = 1
    assert raid.pressure(b, {}, flags).curve(True) == (0,) * 4


def test_threshold_respects_earlier_disadvantage_and_does_not_pool_movers_in_route_mode():
    def p(first, second):
        return raid.Pressure(
            *(tuple(raid.Route((), n) for n in seq) for seq in (first, second))
        )

    a = p((0, 8, 9, 9), (0, 0, 7, 7))
    b = p((0, 1, 2, 2), (0, 0, 0, 0))
    d = raid.Decision(a, b, False, False)
    assert d.rescue("route") and not d.rescue("support")
    c = p((1, 1, 1, 1), (0, 0, 0, 0))
    assert replace(d, new=c).rescue("support")
    assert not replace(d, old=p((0, 9, 9, 9), (0, 0, 0, 0))).rescue("route")
    with pytest.raises(ValueError, match="mode"):
        d.rescue("unknown")


@pytest.mark.parametrize(
    "r", list(stress.cases()), ids=lambda r: f"{r['group']}-{r['game']}"
)
def test_witnesses_use_only_public_history_and_replay_on_the_sampled_armies(r):
    v, q = unpack(r)
    s = r["offer"]
    worlds = sample(v)
    d = raid.compare(v, q, worlds)
    audit.witnesses(v, q, worlds, d)
    for b in (worlds[0], worlds[-1]):
        for args in unchanged(v, b, s["first"], s["prefix"]):
            assert raid.compare(audit.reconstruct(*args), q, worlds[::-1]) == d
    if r["game"] == 24:
        assert d.front and d.covers and q.new == (36, 35)
        assert not d.rescue("front") and d.rescue("priority")
    if r["game"] == 39:
        assert d.front and not d.covers and q.old == (19, 13)
        assert not d.rescue("priority") and not d.rescue("support")
    if r["game"] == 42:
        assert not d.front and d.rescue("priority") and q.new == (47, 42)


def test_invalid_views_armies_and_moves_fail_closed():
    v, q = unpack(case(39))
    worlds = sample(v)
    with pytest.raises(ValueError, match="sample"):
        raid.compare(v, q, worlds[:-1])
    with pytest.raises(ValueError, match="quiet"):
        raid.compare(v, margin.Offer(q.old, q.old), worlds)
    b = list(v.board)
    b[b.index(-13)] = -8
    with pytest.raises(ValueError, match="unmasked"):
        raid.compare(replace(v, board=tuple(b)), q, worlds)
    d = raid.compare(v, q, worlds)
    lead = d.old.lead
    wrong = replace(d.old, lead=(*lead[:-1], replace(lead[-1], count=31)))
    with pytest.raises(ValueError, match="count"):
        audit.witnesses(v, q, worlds, replace(d, old=wrong))
    worlds[0][ORIGINS[0]] = -12
    worlds[0][ORIGINS[1]] = -12
    with pytest.raises(ValueError, match="stock"):
        raid.compare(v, q, worlds)


@pytest.mark.parametrize(
    "game,mode,take",
    [
        (24, "front", False),
        (24, "priority", True),
        (39, "priority", False),
        (39, "support", False),
        (42, "priority", True),
    ],
)
def test_rejection_also_consumes_one_chance_and_commitments_take_precedence(
    game, mode, take, monkeypatch
):
    r = case(game)
    v, q = unpack(r)
    s = r["offer"]
    worlds = sample(v)

    def draw(*args, **kw):
        assert mode == "support"
        return worlds

    monkeypatch.setattr(raid.paired_reserve, "sample", draw)
    monkeypatch.setattr(margin, "propose", lambda *a: q)
    base = SimpleNamespace(
        actor=None,
        base=SimpleNamespace(nets=None),
        step=lambda own, seat, *a: (rotate(q.old, seat), advance140.State()),
    )
    player = raid.Player(base, mode)
    for seat in (0, 1):
        args = (
            s["own"][::-1] if seat else s["own"],
            seat,
            s["first"] ^ seat,
            list(map(reverse, s["prefix"])) if seat else s["prefix"],
        )
        m, z = player.step(*args)
        assert m == rotate(q.new if take else q.old, seat)
        assert z.used and z.base == advance140.State()
        for state in (z, margin.State(advance140.State(warned=True))):
            assert player.step(*args, state) == (rotate(q.old, seat), z)


def test_matched_sample_reports_reject_incomplete_scores(tmp_path):
    from scripts import raid_report

    partial = tmp_path / "partial"
    partial.write_text('{"group":"160","game":1}\n')
    with pytest.raises(ValueError, match="misordered games"):
        raid_report.group(partial, "160")
    with pytest.raises(ValueError, match="misordered draw"):
        raid_report.check([], [])
    with pytest.raises(ValueError, match="different controls"):
        audit.verify(({"group": "159"}, {"group": "160"}))


def test_rescue_can_open_a_long_rail_even_when_the_known_threat_is_removed():
    import json
    from pathlib import Path

    from scripts.raid_gaps import opened

    rows = json.loads(Path(__file__).with_name("raid_gaps.json").read_text())
    expected = {
        41: {(40, 50): True},
        51: {},
        56: {(40, 50): True},
        85: {(54, 52): True},
    }
    for r in rows:
        s = r["offer"]
        s["own"] = [0] * 30 + s["own"]
        v, q = unpack(r)
        assert opened(v, q) == expected.pop(r["game"])
        if r["game"] == 41:
            assert raid.covers(v, q) and q.new == (45, 46)
            assert v.board[45] == 6 and v.board[50] == 3
        for args in unchanged(v, sample(v)[0], s["first"], s["prefix"]):
            assert opened(audit.reconstruct(*args), q) == opened(v, q)
    assert not expected
