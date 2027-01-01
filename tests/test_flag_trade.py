"""Pre-contact flag exchange estimates and frozen control comparisons."""

import json
from dataclasses import replace
from types import SimpleNamespace

import pytest
from test_attack_cost import army, fake

from junqi.envs.game import private_setup, rotate
from junqi.search import commander_trade as trade
from junqi.search import front_cover, regroup, riposte, tempo_cover
from scripts import flag_trade_fit as fit
from scripts import flag_trade_probe as probe
from scripts import reexposure_games as games
from scripts import tempo_check, tempo_report, tempo_shadow, tempo_switch
from scripts.branch_audit import unchanged


@pytest.mark.parametrize(
    "key,expected",
    [("70", {21: {9, 10}, 26: {9}}), ("111", {20: {9, 10}, 21: {9, 10}, 26: {9}})],
)
def test_trade_support_excludes_bombs_from_the_first_row(key, expected):
    v, _, _, m, a = probe.position(key)
    assert trade.replies(v, m) == expected
    assert v.board[a[0]] == 10
    with pytest.raises(ValueError, match="commander"):
        trade.replies(v, a)
    with pytest.raises(ValueError, match="unmasked"):
        trade.replies(replace(v, board=(-10,) + v.board[1:]), m)


def test_mass_is_for_the_two_recapture_identities(monkeypatch):
    v, _, _, m, _ = probe.position("111")
    rows = {20: {9: 0.25, 10: 0.1}, 21: {9: 0.30, 10: 0.15}, 26: {9: 0.1}}
    monkeypatch.setattr(riposte, "belief", lambda *args: rows)
    x = trade.features(None, v, m)
    assert x == pytest.approx(
        [
            0.65 / 0.9,
            3,
            0.65,
            0.30,
            0.30,
            0.30,
            0.30,
            2,
            0.25,
            0.15,
            0.15,
            0.15,
            0.15,
            1,
            5,
        ]
    )
    assert trade.estimate(None, None) is None
    for certain in (0, 1):
        assert trade.estimate(None, [certain]) == certain


def test_unwinnable_first_contact_cannot_have_a_recapture(monkeypatch):
    v, _, _, m, _ = probe.position("70")
    monkeypatch.setattr(trade, "Guard", lambda *args: SimpleNamespace(known={27: {9}}))
    assert trade.features(None, v, m) is None


@pytest.mark.parametrize("key", ["70", "111"])
@pytest.mark.parametrize("p", [0.49, 0.5, None])
def test_decision_and_consumed_watch_across_enemy_substitutions(key, p, monkeypatch):
    v, f, h, m, a = probe.position(key)
    q = front_cover.Offer(m, (m[0], 36), 0.65)
    monkeypatch.setattr(front_cover, "offer", lambda *args: q)
    monkeypatch.setattr(regroup, "develop", lambda *args: a)
    monkeypatch.setattr(
        riposte, "belief", lambda *args: {i: {9: 0.25, 10: 0.2} for i in (20, 21, 26)}
    )
    monkeypatch.setattr(trade, "estimate", lambda *args: p)
    veto = p == 0.5
    watch = None if veto else regroup.Watch(v, m, a)
    player = trade.Player(fake(m), {}, {})
    setups = [army(v, seed) for seed in range(4)]
    assert len(set(map(tuple, setups))) == 4
    for b in setups:
        for args in unchanged(v, b, f, h):
            assert player.step(*args) == (
                rotate(m if veto else a, args[1]),
                regroup.State(decided=True, watch=watch),
            )


def test_conditional_training_does_not_treat_missing_recapture_as_a_bomb():
    a = [0, 32, 27, 1, -1, -1]
    assert fit.revealed(a, [1, 21, 27, 3, 58, 1]) == 1
    assert fit.revealed(a, [1, 21, 27, 3, 58, -1]) == 0
    assert fit.revealed(a, None) is None
    assert fit.revealed(a, [1, 21, 26, 3, -1, -1]) is None
    assert fit.revealed(a, [1, 21, 27, 2, -1, -1]) is None
    assert fit.revealed([0, 32, 27, 3, 58, 3], [1, 21, 27, 0, -1, -1]) is None
    with pytest.raises(ValueError, match="missing own flag"):
        fit.revealed(a, [1, 21, 27, 3, -1, -1])


@pytest.mark.parametrize("tag", ["158", "167", "169", "170"])
def test_out_of_sample_labels_never_fit(tag):
    with pytest.raises(ValueError, match="training group"):
        fit.train([{"key": [tag, 1, 0], "rows": []}])


def test_new_seed_excludes_mirror_overlap_and_swaps_initiative():
    rows = list(games.jobs(games.RECHECK))
    assert len(rows) == 256
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        assert a[2] == b[2] and (a[3], b[3]) == (0, 1)


def test_lock_rejects_changed_model_and_wrong_role(tmp_path):
    path = tmp_path / "model"
    path.write_text(json.dumps({"full": {"bad": {}}}))
    with pytest.raises(ValueError, match="risk model"):
        tempo_check.frozen(path)
    g = {"group": "170", "game": 1, "side": 0, "first": 0, "score": 1}
    with pytest.raises(ValueError, match="paired control"):
        tempo_report.join(g, dict(g, side=1, base=1))
    with pytest.raises(ValueError, match="unexpected intervention"):
        tempo_report.join(g, dict(g, base=1))


def test_ply_zero_and_second_fork_are_separate(monkeypatch):
    g = {
        "group": "170",
        "game": 1,
        "side": 0,
        "first": 0,
        "score": 1,
        "events": [[0, 32, 27, 1, -1, -1]],
    }
    m, a, z = [32, 27], [39, 34], [30, 36]
    h = [[0, *a, 0, -1, -1], [1, 16, 21, 0, -1, -1], [0, *z, 0, -1, -1]]
    row = dict(g, base=1, suffix=h, decisions=[[0, m, a], [2, m, z]])
    monkeypatch.setattr(tempo_report.redeploy_match, "score", lambda *args: None)
    assert tempo_report.join(g, row) == h
    h[1][1] = 27
    with pytest.raises(ValueError, match="invalid repeat"):
        tempo_report.join(g, row)
    with pytest.raises(ValueError, match="unlogged divergence"):
        tempo_check.audit(None, None, None, g["events"], h, [])


def test_061_opponent_receives_only_private_view(monkeypatch):
    v, f, h, m, _ = probe.position("111")
    monkeypatch.setattr(games.ev.web, "player", fake(m), raising=False)
    seen = []

    def choose(actor, u):
        seen.append(u)
        return m

    monkeypatch.setattr(tempo_check, "choose", choose)
    for args in unchanged(v, army(v, 1), f, h):
        assert tempo_check.Legacy().step(*args, None) == (rotate(m, args[1]), None)
    assert seen == [v, v]


@pytest.mark.parametrize(
    "key,sources",
    [
        ("161-16", {20, 21, 26}),
        ("161-64", {15, 26}),
        ("161-67", {15, 21}),
        ("170-72", {23, 24, 28}),
        ("70", {29}),
        ("111", set()),
    ],
)
def test_check_the_substitute_before_leaving_the_officer_in_place(
    key, sources, monkeypatch
):
    v, f, h, m, a = probe.position(key)
    assert tempo_cover.hazards(v, a) == sources
    assert not tempo_cover.hazards(v, None)
    with pytest.raises(ValueError, match="quiet"):
        tempo_cover.hazards(v, m)
    with pytest.raises(ValueError, match="unmasked"):
        tempo_cover.hazards(replace(v, board=(-7,) + v.board[1:]), a)
    monkeypatch.setattr(
        front_cover, "offer", lambda *args: front_cover.Offer(m, (m[0], 36), 0.65)
    )
    monkeypatch.setattr(regroup, "develop", lambda *args: a)
    player = tempo_cover.Player(fake(m), {})
    w = None if sources else regroup.Watch(v, m, a)
    for seed in range(4):
        for args in unchanged(v, army(v, seed), f, h):
            assert player.step(*args) == (
                rotate(m if sources else a, args[1]),
                regroup.State(decided=True, watch=w),
            )


def test_a_turn_can_trade_a_bomb_but_cannot_take_an_army_commander():
    v, _, _, m, a = probe.position("161-64")
    b = list(v.board)
    b[m[0]], b[a[0]] = b[a[0]], b[m[0]]
    assert b[a[0]] == 8
    assert 26 in tempo_cover.hazards(v, a)
    assert 26 not in tempo_cover.hazards(replace(v, board=tuple(b)), a)


def test_switching_opponents_separates_prefix_and_response():
    control = [[1, 20, 21, 0], [0, 30, 25, 1], [1, 21, 25, 3]]
    assert tempo_switch.common(control, control) == 3
    assert tempo_switch.common(control, control[:2]) == 2
    assert tempo_switch.common(control, [control[0], [0, 32, 36, 0]]) == 1
    assert tempo_switch.common(control, [[1, 20, 25, 1]]) == 0


def test_opponent_switch_rejects_a_different_own_fork(monkeypatch):
    g = {
        "group": "158",
        "game": 1,
        "board": [],
        "first": 0,
        "score": 1,
        "events": [[0, 30, 25, 1]],
    }
    r = {"decisions": [[0, [30, 25], [35, 36]]], "score": 0}
    monkeypatch.setattr(games.ev.web, "player", object(), raising=False)
    monkeypatch.setattr(games, "verified", lambda *args: (g["events"], 1))
    monkeypatch.setattr(tempo_check, "run", lambda *args, **kw: {})
    monkeypatch.setattr(
        tempo_report, "join", lambda _, row: [[0, 35, 36, 0]] if row else None
    )
    with pytest.raises(ValueError, match="different decision"):
        tempo_switch.run((g, r), head={})


def test_shadow_counts_public_results_without_guessing_the_capture_price():
    v, _, _, _, a = probe.position("161-64")
    assert not tempo_shadow.quiet(v, a, None)
    assert tempo_shadow.quiet(v, a, [1, 15, 20, 3, -1, -1]) == {
        "bomb": 1,
        "bomb_exposed": 1,
        "bomb_hit": 1,
        "bomb_hit_from_warning": 1,
    }
    v, _, _, _, a = probe.position("161-67")
    counts = tempo_shadow.quiet(v, a, [1, 21, 20, 1, -1, -1])
    assert counts["officer_exposed"] == counts["officer_hit_from_warning"] == 1
    assert "officer_hit" not in tempo_shadow.quiet(v, a, [1, 21, 20, 3, -1, -1])


def test_volunteer_diagnostic_works_on_own_setup_and_public_events_only():
    v, f, h, _, a = probe.position("161-64")
    h = h + [[0, *a, 0, -1, -1], [1, 15, 20, 3, -1, -1]]

    counts = [
        tempo_shadow.scan(
            None, None, None, private_setup(army(v, seed), 0), f, h, shadow=False
        )
        for seed in range(3)
    ]
    assert counts[0] == counts[1] == counts[2]
    assert counts[0]["bomb_hit_from_warning"] == 1


def test_missing_public_prefix_fails_before_evaluation():
    _v, f, h, m, a = probe.position("70")
    prev = h[:-1] + [[1, 0, 1, 0, -1, -1]]
    with pytest.raises(ValueError, match="first fork"):
        tempo_check.audit(
            None,
            None,
            f,
            h + [[0, *m, 1, -1, -1]],
            prev + [[0, *a, 0, -1, -1]],
            [(len(h), m, a)],
        )


def test_plain_uses_only_the_public_prefix_before_the_first_reply(monkeypatch):
    v, f, h, m, _ = probe.position("70")
    monkeypatch.setattr(games.ev.web, "player", fake(m), raising=False)
    seen = []

    def prior(actor, u):
        seen.append(u)
        return [float(x == m) for x in u.actions]

    monkeypatch.setattr(tempo_switch, "neural_prior", prior)
    player = tempo_switch.Resume(tempo_switch.Plain(), h)
    for args in unchanged(v, army(v, 5), f, h):
        own, seat, first, raw = args
        assert player.step(own, seat, first, raw[:1], None) == (
            rotate(h[1][1:3], seat),
            None,
        )
        assert player.step(*args, None) == (rotate(m, seat), None)
    assert seen == [v, v]
