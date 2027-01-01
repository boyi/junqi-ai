"""Public momentum, hidden substitutions, and paired comparisons."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
from test_attack_cost import army, fake

from junqi.envs.game import private_setup, reconstruct, rotate
from junqi.search import front_cover, press, regroup, retry_cover, tempo_cover
from scripts import (
    press_audit,
    press_fit,
    press_games,
    press_mirror,
    press_probe,
    press_shadow,
    press_verify,
    tempo_check,
)
from scripts.branch_audit import unchanged


def event(s, i, j, c=0):
    return [s, i, j, c, -1, -1]


def test_public_exchange_only_credits_the_surviving_attacker():
    h = [
        event(0, 32, 27, 1),
        event(1, 19, 18),
        event(0, 27, 21),
        event(1, 18, 19),
        event(0, 21, 20, 1),
    ]
    x = press.activity(h)
    assert x["contact"] == x["later"] == x["chain"] == 1
    assert x["advance"] == 3
    assert x["return"] == x["replace"] == 0
    h = [event(0, 32, 27, 1), event(1, 21, 27, 1), event(0, 26, 27, 1)]
    x = press.activity(h)
    assert x["contact"] == x["chain"] == 0
    # Both sides recaptured, so their signed contributions cancel.
    assert x["return"] == x["replace"] == 0
    assert press.activity(h[:2])["return"] == press.activity(h[:2])["replace"] == -1
    h[0][3] = 0
    assert press.activity(h)["return"] == press.activity(h)["replace"] == 1


def test_mutual_removal_and_reoccupation_do_not_inherit_a_winning_streak():
    h = [
        event(0, 32, 27, 1),
        [1, 21, 27, 3, 56, 1],
        event(0, 28, 27),
        event(1, 18, 23),
        event(0, 27, 26, 1),
    ]
    x = press.activity(h)
    assert x["chain"] == x["return"] == x["reveal"] == 0
    assert x["replace"] == 0 and x["advance"] == 3


def test_failed_attack_leaves_the_defender_in_place_and_credits_no_win():
    h = [event(0, 32, 27, 1), event(1, 21, 27, 2), event(0, 27, 26, 1)]
    x = press.activity(h)
    assert x["contact"] == 2
    assert x["chain"] == 1 and x["return"] == 0


def test_turnover_and_public_reveals_have_signed_values():
    h = [
        event(0, 35, 30),
        event(1, 25, 30, 1),
        event(0, 31, 30, 2),
        event(1, 30, 35, 1),
    ]
    h[2][4] = 56
    x = press.activity(h, 0)
    assert x["advance"] == -2 and x["chain"] == -1
    assert x["contact"] == x["reveal"] == x["terminal"] == -1
    assert x["later"] == -2
    with pytest.raises(ValueError, match="order"):
        press.activity(h[1:])
    with pytest.raises(ValueError, match="terminal"):
        press.activity(h, 2)


def features(value):
    return {s: dict.fromkeys(press.FIELDS, value) for s in press.STYLES}


def test_unanimity_and_material_over_the_whole_continuation():
    x = features(-1)
    assert press.dominated(x)
    for name in ("chain", "advance"):
        y = features(-1)
        y["fast"][name] = 0
        assert not press.dominated(y)
    x["tail"]["later"] = 1
    assert not press.dominated(x)
    x["tail"]["later"] = 0.5
    assert press.dominated(x)
    assert press.delay({"fast": 0.5, "tail": 0.1})
    assert not press.delay({"fast": 0.49, "tail": 0.35})


@pytest.mark.parametrize("key", ["21", "63", "95", "113", "240"])
def test_five_live_forks_are_public_and_uncovered_by_the_previous_guard(key):
    own, v, h, m, a = press_probe.position(key)
    assert own[:30] == [0] * 30
    assert m in v.actions and front_cover.eligible(v.board, v.moved, m)
    assert a in v.actions and not tempo_cover.hazards(v, a)
    first = h[0][0]
    for seed in range(3):
        for args in unchanged(v, army(v, seed), first, h):
            assert reconstruct(*args) == v


@pytest.mark.parametrize("key", press_probe.CASES)
def test_deferring_the_commander_after_d4_e4_depends_only_on_the_view(key, monkeypatch):
    _, v, h, m, a = press_probe.position(key)
    assert v.history == ((1, 18, 23, 0, 0, -1, -1),)
    assert v.board[m[0]] == 9 and v.board[a[0]] == 7 and a == (41, 36)
    q = front_cover.Offer(m, (m[0], 38), 0.7)
    monkeypatch.setattr(front_cover, "offer", lambda *args: q)
    monkeypatch.setattr(regroup, "develop", lambda *args: a)
    monkeypatch.setattr(press, "forecast", lambda *args: features(-1))
    monkeypatch.setattr(press, "estimates", lambda *args: {"fast": 0.2, "tail": 0.4})
    base = fake(m)
    for seed in range(3):
        for args in unchanged(v, army(v, seed), 1, h):
            move = rotate(m, args[1])
            assert tempo_cover.Player(base, {}).step(*args)[0] == rotate(a, args[1])
            for bot in (press.Initiative(base, {}), press.Player(base, {}, {})):
                assert bot.step(*args) == (move, regroup.State(decided=True))


def test_paired_rollouts_are_order_independent_and_reject_a_real_rank(monkeypatch):
    own, v, _, m, a = press_probe.position("63")
    worlds = [army(v, i) for i in range(4)]
    monkeypatch.setattr(press, "COUNT", len(worlds))

    def choose(base, u, which):
        press.check(u)
        return u.actions[-1 if which == "fast" else 0]

    monkeypatch.setattr(press.handoff_forecast, "choose", choose)
    monkeypatch.setattr(regroup, "assess", lambda *args: SimpleNamespace(move=None))
    x = press.rollout(None, None, v, m, a, worlds)
    assert x == press.rollout(None, None, v, m, a, worlds[::-1])
    assert all(tuple(x[s]) == press.FIELDS for s in press.STYLES)
    with pytest.raises(ValueError, match="incomplete"):
        press.rollout(None, None, v, m, a, worlds[:-1])
    with pytest.raises(ValueError, match="illegal"):
        press.rollout(None, None, v, m, m, worlds)
    with pytest.raises(ValueError, match="unmasked"):
        press.forecast(None, None, replace(v, board=(-8,) + v.board[1:]), m, a)
    broken = worlds[0].copy()
    broken[30], broken[31] = own[31], own[30]
    with pytest.raises(ValueError, match="observation"):
        press.rollout(None, None, v, m, a, [broken] * len(worlds))


def test_a_delay_is_not_compared_with_itself_after_a_guard_rejection(monkeypatch):
    _, v, _, m, a = press_probe.position("63")
    monkeypatch.setattr(tempo_cover, "hazards", lambda *args: {10})
    x, _, use = press_verify.decision(None, None, None, v, m, a)
    assert x is None and not any(use.values())


def row(group, n, score):
    return {
        "key": [group, n, 0, 0],
        "features": features(score),
        "base": 0,
        "wait": score,
        "network": 1,
        "other": 1 - score,
    }


def test_each_head_uses_its_own_matched_terminal_pair():
    rows = [row("167", 1, 0), row("168", 1, 1)]
    model = press_fit.fit(rows)
    assert press_fit.target(rows[1], "tail") == 0
    assert press_fit.target(rows[1], "fast") == 1
    scores = press.estimates(model, features(1))
    assert scores["fast"] > 0.5 > scores["tail"]
    with pytest.raises(ValueError, match="duplicate"):
        press_fit.fit(rows + [dict(rows[1], key=["168", 1, 0, 1])])
    with pytest.raises(ValueError, match="feature order"):
        press.estimates(dict(model, fields=[]), features(1))


@pytest.mark.parametrize("group", ["170", "171", "158"])
def test_never_fit_on_a_test_batch(group):
    with pytest.raises(ValueError, match="unseen"):
        press_fit.fit([row(group, 1, 1)])


def test_reject_unmatched_arm_or_controller(monkeypatch):
    _, v, h, m, a = press_probe.position("63")
    g = {"group": "170", "game": 63, "side": 1, "first": 1, "score": 1}
    r = {"decisions": [[len(h), m, a]], "score": 0}
    x = {
        "key": ["170", 63, 1, 1],
        "t": 1,
        "attack": m,
        "wait": a,
        "features": features(0),
    }
    alt = dict(g, base=1, wait=0, same=True, reached=True, t=1)
    monkeypatch.setattr(press_games, "fork", lambda *args: (v, m, a, h))
    assert press_fit.check(g, r, x, alt)
    with pytest.raises(ValueError, match="different replay"):
        press_fit.check(g, r, x, dict(alt, side=0))
    with pytest.raises(ValueError, match="different forecast"):
        press_fit.check(g, r, dict(x, t=0), alt)
    with pytest.raises(ValueError, match="score"):
        press_fit.check(g, r, x, dict(alt, base=0))
    with pytest.raises(ValueError, match="exposure"):
        press_fit.check(g, r, x, dict(alt, skip=True))


def test_new_layouts_are_separate_and_must_be_requested(monkeypatch):
    games = press_games.games
    assert len(list(games.jobs(games.PRESS))) == 256
    monkeypatch.setattr(games, "stream", lambda _: [{"group": "171"}])
    with pytest.raises(ValueError, match="held-out"):
        list(tempo_check.source(["path"]))


def test_probe_selects_opponents_by_first_move_only(monkeypatch):
    views = [press_probe.position(k)[1] for k in press_probe.CASES]
    draws = [army(views[0], i) for i in range(3)]
    monkeypatch.setattr(press_probe.paired_reserve, "sample", lambda *args, **kw: draws)
    monkeypatch.setattr(press_probe, "COUNT", 2)

    def step(own, seat, first, h):
        assert not h and first == seat and not any(x < 0 for x in own)
        canonical = own[::-1] if seat else own
        reject = canonical == private_setup(draws[0], 1)[::-1]
        return rotate((25, 30) if reject else (18, 23), 1 - seat), None

    base = SimpleNamespace(actor=None, base=SimpleNamespace(nets=None), step=step)
    n, selected = press_probe.opponents(base, views)
    assert n == 3 and selected == [tuple(b[:30]) for b in draws[1:]]
    with pytest.raises(ValueError, match="shared"):
        press_probe.opponents(base, [views[0]])


def test_followups_require_the_same_surviving_piece_and_stop_at_ten_plies():
    root = event(0, 32, 27, 1)
    assert (
        press_shadow.contact([root, event(1, 21, 27, 2), event(0, 27, 26, 1)])["follow"]
        == 1
    )
    delayed = [root, event(1, 15, 16), event(0, 27, 21)] + [
        event(1, 16, 15),
        event(0, 21, 20, 1),
    ]
    assert press_shadow.contact(delayed)["follow"] == 1
    reassigned = [
        root,
        event(1, 21, 27, 3),
        event(0, 26, 27),
        event(1, 15, 16),
        event(0, 27, 22, 1),
    ]
    assert press_shadow.contact(reassigned)["follow"] == 0
    long = [root] + [
        event(1, 21, 20),
        event(0, 31, 32),
        event(1, 20, 21),
        event(0, 32, 31),
    ] * 2
    assert (
        press_shadow.contact(long + [event(1, 21, 20), event(0, 27, 22, 1)])["follow"]
        == 0
    )
    assert press_shadow.contact([event(0, 32, 27, 3)])["won"] == 0


def test_no_disclosure_or_fabricated_match_in_human_summary():
    own, _, h, m, _ = press_probe.position("63")
    trace = h + [event(0, *m, 1), event(1, 22, 27, 3)]
    assert press_shadow.scan(None, None, None, own, 1, trace, shadow=False) == {
        "attacks": 1,
        "won": 1,
    }


def test_activity_is_local_to_the_decision():
    h = [event(1, 20, 21), event(0, 32, 27, 1), event(1, 22, 27, 3)]
    obs = press_audit.observed(h, 1)
    assert obs == {"net": 1, "advance": 1, "chain": 0}
    assert press_audit.difference(obs, obs) == dict.fromkeys(obs, 0)


def test_replay_keys_respect_the_offered_attack(monkeypatch, tmp_path):
    g = {"group": "171", "game": 1, "side": 0, "first": 1}
    r = {"decisions": [[1, [32, 27], [41, 36]]]}
    path = tmp_path / "x"
    path.write_text('{"key":["171",1,0,1],"t":1,"attack":[30,25],"wait":[41,36]}\n')
    monkeypatch.setattr(press_games, "altered", lambda *args: [(g, r)])
    with pytest.raises(ValueError, match="prefix"):
        list(press_verify.source([], "test", None, path))


def test_only_the_named_control_schedule_can_be_consumed(monkeypatch):
    monkeypatch.setattr(
        press_games.handoff_trial, "source", lambda paths: [{"group": "170"}]
    )
    with pytest.raises(ValueError, match="opening group"):
        list(press_games.controls(["wrong"], "test"))
    with pytest.raises(ValueError):
        list(press_games.controls(["short"], "fit"))


@pytest.mark.parametrize("mode", ["exposed", "safe", "decline"])
def test_233_recheck_the_bomb_when_the_commander_has_vacated_g5(monkeypatch, mode):
    own, v, h, m, a = press_probe.position("171-233")
    root = reconstruct(own, 0, 1, h[:1])
    watch = regroup.Watch(root, m, (34, 38))
    assert root.board[34] == 9 and v.board[34] == 0
    assert watch.due(v) == (30, 25)
    assert v.board[39] == 10 and a == (39, 34)
    assert tempo_cover.hazards(v, a) == {29}
    choice = a
    if mode == "decline":
        choice = None
        monkeypatch.setattr(
            tempo_cover, "hazards", lambda *args: pytest.fail("no move to check")
        )
    elif mode == "safe":
        choice = next(
            x
            for x in v.actions
            if x[0] != 30 and not v.board[x[1]] and not tempo_cover.hazards(v, x)
        )
    monkeypatch.setattr(regroup, "assess", lambda *args: SimpleNamespace(move=choice))
    pending = regroup.State(decided=True, watch=watch)
    done = regroup.State(decided=True)
    base = fake(m)
    for seed in range(5):
        for args in unchanged(v, army(v, seed), 1, h):
            expected = rotate(choice if mode == "safe" else m, args[1])
            assert tempo_cover.Player(base, {}).step(*args, pending) == (
                rotate(choice or m, args[1]),
                done,
            )
            assert retry_cover.Player(base, {}).step(*args, pending) == (expected, done)


def test_mirror_respects_turns_captures_flags_and_order_of_legal_actions():
    board = tuple(range(60))
    assert press_mirror.flip(press_mirror.flip(board)) == board
    h = [[1, 21, 27, 3, 56, 1], event(0, 30, 25)]
    reflected = [[1, 23, 27, 3, 58, 3], event(0, 34, 29)]
    assert press_mirror.reflected(h) == reflected
    assert press_mirror.reflected(reflected) == h
    a = SimpleNamespace(actions=[(30, 25), (32, 27), (34, 29)])
    b = SimpleNamespace(actions=[(32, 27), (34, 29), (30, 25)])
    p, q = press_mirror.average((a, b), ([0.6, 0.1, 0.3], [0.1, 0.2, 0.7]))
    assert p == pytest.approx([0.4, 0.1, 0.5])
    assert q == pytest.approx([0.1, 0.4, 0.5])
    b.actions[-1] = (31, 26)
    with pytest.raises(ValueError, match="legal"):
        press_mirror.average((a, b), (p, q))


@pytest.mark.parametrize("seat", [0, 1])
def test_mirror_prior_compares_the_same_actions_in_both_seats(monkeypatch, seat):
    own, v, h, _, _ = press_probe.position("63")
    if seat:
        own = list(reversed(own))
        h = [list(press_games.games.reverse(e)) for e in h]
    u = reconstruct(
        list(press_mirror.flip(own)), seat, 1 - seat, press_mirror.reflected(h)
    )

    def prior(actor, view):
        return [{(30, 25): 0.6, (32, 27): 0.4}.get(a, 0.0) for a in view.actions]

    monkeypatch.setattr(press_mirror, "neural_prior", prior)
    actor = SimpleNamespace(search=SimpleNamespace(refine=lambda a, v, p: p))
    assert (30, 25) in v.actions and (30, 25) in u.actions
    x = press_mirror.diagnose(actor, [v, u], seat)
    assert (
        x["network"] == x["search"] == [rotate(m, seat) for m in [(30, 25), (34, 29)]]
    )
    assert x["shared"] == [rotate((32, 27), seat)] * 2
