"""Public threat identity, payoff attribution and physical-seat invariance."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
from junqi._engine import moves
from test_attack_cost import army, fake

from junqi.envs.game import reconstruct, rotate
from junqi.models import redeploy
from junqi.search import advance140, front_cover, interpose, regroup
from junqi.search.clean_capture import conceded
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard, after
from scripts import redeploy_fit, redeploy_match, redeploy_shadow, regroup_trial
from scripts.branch_audit import unchanged


def case(name="172"):
    x = json.loads(Path(__file__).with_name("redeploy_cases.json").read_text())[name]
    own = [0] * 30 + x["own"]
    h = x["events"]
    f = x["first"]
    t = x["t"]
    root = reconstruct(own, 0, f, h[:t])
    w = regroup.Watch(root, tuple(x["attack"]), tuple(h[t][1:3]))
    return own, f, h, w, reconstruct(own, 0, f, h), tuple(x["repeat"])


@pytest.mark.parametrize(
    "tail,expected",
    [
        ([], (30, 25)),
        ([[0, 30, 36, 0], [1, 25, 26, 0], [0, 36, 30, 0], [1, 26, 25, 0]], None),
        ([[0, 30, 36, 0], [1, 12, 36, 1], [0, 40, 36, 0]], None),
        ([[0, 30, 36, 0], [1, 12, 36, 2]], (36, 25)),
        ([[0, 32, 25, 2]], (30, 25)),
        ([[0, 32, 25, 1], [1, 12, 25, 1]], None),
        ([[0, 30, 27, 1]], (27, 25)),
        ([[0, 30, 27, 3]], None),
        ([[0, 30, 27, 2]], None),
    ],
)
def test_public_identity_is_not_reassigned(tail, expected):
    assert regroup.track(30, 25, tail) == expected


@pytest.mark.parametrize(
    "name,opening,remaining",
    [
        ("172", {20, 26, 27}, {20, 26, 27}),
        ("141", {19, 24, 28}, {24, 28}),
    ],
)
def test_public_origins_not_squares(name, opening, remaining):
    _, _, _, w, v, m = case(name)
    assert w.due(v) == m
    root = regroup.defenders(w.root, w.attack)
    assert root == opening
    assert root & regroup.defenders(v, m) == remaining
    if name == "141":
        # The D5 piece passed through E4. Its move does not create a new identity.
        assert Evidence(w.root.history).at[23] == 19
        assert Evidence(v.history).at[27] == 19


def test_no_hidden_rank_or_plan_from_another_game():
    _, _, _, w, v, m = case()
    with pytest.raises(ValueError, match="unmasked"):
        regroup.defenders(replace(v, board=(-8,) + v.board[1:]), m)
    with pytest.raises(ValueError, match="unrelated"):
        replace(w, played=(30, 31)).due(v)
    with pytest.raises(ValueError, match="unrelated"):
        w.due(replace(v, history=v.history[:-1]))
    b = list(v.board)
    b[30], b[31] = b[31], b[30]
    with pytest.raises(ValueError, match="unrelated"):
        w.due(replace(v, board=tuple(b)))
    with pytest.raises(ValueError, match="not a retry"):
        regroup.assess(None, None, w, v, w.played)


def test_window_is_bounded_even_if_the_piece_returns(monkeypatch):
    _, _, _, w, v, _ = case()
    monkeypatch.setattr(regroup, "WINDOW", len(v.history) - len(w.root.history))
    assert w.due(v) is None


def test_11_interposing_a_second_officer_is_not_a_safe_rescue():
    _, _, _, w, v, m = case("11")
    g = Guard(v, Evidence(v.history))
    a = (41, 40)
    assert w.due(v) == m and a in v.actions and v.board[41] == 7
    assert g.known[5] == {7, 8, 9}
    assert not conceded(g, a) and interpose.intruders(g, a) == {5}
    b = after(after(g.possible, *a), 5, 40)
    assert max(b[x] for x, y in moves(b, 0) if y == 40) == 5
    assert interpose.veto(v, a)
    assert not interpose.veto(v, m)
    assert not interpose.veto(v, (41, 46))


@pytest.mark.parametrize(
    "ranks,reinforcement,expected",
    [
        ({7, 8, 9}, 5, {5}),
        ({6, 7, 8, 9}, 5, set()),
        ({7}, 5, set()),
        ({7, 10}, 5, set()),
        ({8, 9}, 5, set()),
        ({7, 8, 9}, 8, set()),
        ({7, 8, 9}, 10, set()),
        ({7, 9}, 8, {5}),
    ],
)
def test_possible_exchange_is_distinct_from_certain_loss(
    ranks, reinforcement, expected
):
    _, _, _, _, v, _ = case("11")
    g = Guard(v, Evidence(v.history))
    g.known = dict(g.known)
    g.known[5] = ranks
    g.possible[45] = reinforcement
    assert interpose.intruders(g, (41, 40)) == expected


@pytest.mark.parametrize(
    "name,risk,new",
    [("172", 0.50, (40, 36)), ("172", 0.499, None), ("141", 0.33, None)],
)
def test_assess_only_renewed_pressure(monkeypatch, name, risk, new):
    _, _, _, w, v, m = case(name)
    monkeypatch.setattr(regroup.riposte, "features", lambda *_: ({}, None))
    monkeypatch.setattr(regroup, "predict", lambda *_: risk)
    monkeypatch.setattr(regroup, "develop", lambda *_: (40, 36))
    d = regroup.assess(fake(m), None, w, v, m)
    assert d.still and d.move == new
    monkeypatch.setattr(regroup, "defenders", lambda u, _: {1} if u == w.root else {2})
    assert not regroup.assess(fake(m), None, w, v, m).move


@pytest.mark.parametrize("name,a", [("172", (40, 36)), ("11", (41, 40))])
def test_substitute_seat_and_alternative_policy(monkeypatch, name, a):
    _, f, h, w, v, m = case(name)
    monkeypatch.setattr(
        regroup, "assess", lambda *_: regroup.Renewal(frozenset({20}), 0.71, a)
    )
    pending = regroup.State(decided=True, watch=w)
    done = regroup.State(decided=True)
    base = fake(m)
    for seed in range(4):
        for args in unchanged(v, army(v, seed), f, h):
            seat = args[1]
            for policy, expected, after_state in (
                (regroup.Player, a, done),
                (regroup.Persistent, a, pending),
                (interpose.Careful, m if name == "11" else a, done),
            ):
                p = policy(base, None, "camp")
                assert p.step(*args, pending) == (rotate(expected, seat), after_state)
                assert p.step(*args, done) == (rotate(m, seat), done)


def test_live_base_plan_cancels_a_reconsideration():
    own, f, h, w, _, m = case()
    pending = regroup.State(decided=True, watch=w)
    live = advance140.State(warned=True)
    base = fake(m)
    base.step = lambda *_: (m, live)
    for policy in (regroup.Player, regroup.Persistent):
        agent = policy(base, None, "develop")
        assert agent.step(own, 0, f, h, pending) == (m, regroup.State(live, True))


def test_development_observes_defence_and_cannot_reverse_immediately(monkeypatch):
    _, _, _, _, v, m = case("11")
    g = Guard(v, Evidence(v.history))
    ms = regroup.options(v, m, g)
    assert (41, 40) in ms and all(i != m[0] and not v.board[j] for i, j in ms)
    assert not regroup.options(replace(v, quiet=60), m, g)
    seen = []

    def screen(u, orig, choices, *, require_three):
        assert u == v and orig == m and require_three
        seen.extend(choices)
        return set()

    monkeypatch.setattr(regroup, "neural_prior", lambda *_: [1.0] * len(v.actions))
    monkeypatch.setattr(regroup.pursuit, "screen", screen)
    assert regroup.develop(fake(m), v, m) is None
    assert set(seen) == set(ms)
    g.forced = True
    assert not regroup.options(v, m, g)


def sample(scores=(0, 1, 0.5), group="167", game=3):
    rows = {"base": [0.0] * len(redeploy.FIELDS)}
    for k in ("camp", "develop"):
        x = dict.fromkeys(redeploy.FIELDS, 0)
        x.update(rank=7, delay=1, retreat=float(k == "camp"))
        rows[k] = redeploy.vector(x)
    return {
        "key": [group, game, 0, 1],
        "x": rows,
        "y": dict(zip(redeploy.ARMS, scores, strict=True)),
    }


@pytest.mark.parametrize(
    "scores,choice",
    [
        ((1, 0, 0.5), "base"),
        ((0, 1, 0.5), "camp"),
        ((0, 0.5, 1), "develop"),
        ((0.5, 0.5, 0.5), "base"),
    ],
)
def test_preferences_learn_relative_returns_and_keep_original_on_ties(scores, choice):
    row = sample(scores)
    model = redeploy.fit([row])
    assert redeploy.select(model, row["x"]) == choice
    assert redeploy.values(model, row["x"])["base"] == 0.0
    reverse = dict(row, x=dict(reversed(list(row["x"].items()))))
    assert redeploy.fit([reverse]) == model
    assert redeploy.select(model, reverse["x"]) == choice


def test_training_does_not_see_new_layouts_and_cannot_duplicate_a_game():
    a = sample()
    cases = [
        [],
        [sample(group="169")],
        [a, a],
        [dict(a, y=dict(a["y"], camp=0.4))],
        [dict(a, y={"base": 0, "camp": 1})],
    ]
    for rows in cases:
        with pytest.raises(ValueError):
            redeploy.fit(rows)
    model = redeploy.fit([a])
    with pytest.raises(ValueError):
        redeploy.select(dict(model, fields=[]), a["x"])
    a["x"]["camp"][-1] = float("nan")
    with pytest.raises(ValueError):
        redeploy.fit([a])
    with pytest.raises(ValueError):
        redeploy.select(model, a["x"])


def test_unavailable_development_is_excluded():
    row = sample()
    for k in ("x", "y"):
        del row[k]["develop"]
    model = redeploy.fit([row])
    assert redeploy.select(model, row["x"]) == "camp"


def test_fit_checks_complete_ordered_records(tmp_path, monkeypatch):
    p = tmp_path / "partial"
    monkeypatch.setitem(redeploy_fit.SCHEDULE, "a", (3, 1))
    items = [{"key": ["a", k, s, s], "base": 0.5} for k in range(1, 5) for s in (0, 1)]
    for rows in (items[1:], items[::-1], items + [items[0]]):
        p.write_text("".join(json.dumps(x) + "\n" for x in rows))
        with pytest.raises(ValueError):
            redeploy_fit.read([p], ("a",))
    p.write_text("".join(json.dumps(x) + "\n" for x in items))
    assert redeploy_fit.read([p], ("a",)) == items


def test_paired_paths_refuse_mismatched_moves_and_scores(monkeypatch):
    g = {"board": [], "first": 1, "events": [[1, 1, 3, 0], [0, 30, 25, 1]]}
    row = {
        "original": [30, 25],
        "move": [30, 36],
        "t": 1,
        "suffix": [[0, 30, 36, 0], [1, 2, 3, 0], [0, 36, 25, 1]],
        "once": 1,
        "follow": 0.5,
        "second": [40, 42],
        "retry": 3,
        "rest": [[0, 40, 42, 0]],
    }

    def result(board, f, line):
        return 1.0 if line[-1][-1] else 0.5

    monkeypatch.setattr(redeploy_match.games.ev.arena, "result", result)
    line = redeploy_match.trajectory(g, row, (30, 36))
    assert line == g["events"][:1] + row["suffix"][:2] + row["rest"]
    for update in (
        {"follow": 1},
        {"once": 0},
        {"retry": 1},
        {"move": [30, 38]},
        {"original": [30, 29]},
        {"second": [40, 43]},
    ):
        with pytest.raises(ValueError):
            redeploy_match.trajectory(g, dict(row, **update), (30, 36))


def test_menu_inputs_are_pre_choice_and_ranker_uses_only_current_observation(
    monkeypatch,
):
    own, f, h, w, v, m = case("172")
    v = w.root
    h = h[: len(v.history)]
    base = fake(m)
    q = front_cover.Offer(m, w.played, 0.7)
    alt = (39, 38)
    assert alt in v.actions
    monkeypatch.setattr(regroup, "develop", lambda *_: alt)
    monkeypatch.setattr(front_cover, "offer", lambda *_: q)
    x = {"win": 0.8, "same_bomb": 0.4, "same_last": 1}
    monkeypatch.setattr(
        redeploy.riposte, "features", lambda *_: (x, Guard(v, Evidence(v.history)))
    )
    monkeypatch.setattr(redeploy, "neural_prior", lambda *_: [0.1] * len(v.actions))
    options, rows = redeploy.menu(base, v, q)
    assert options == {"base": m, "camp": w.played, "develop": alt}
    assert rows["base"] == [0.0] * len(redeploy.FIELDS)
    for selected, move in options.items():
        monkeypatch.setattr(redeploy, "select", lambda *args, p=selected: p)
        player = redeploy.Player(base, None, None)
        result = player.step(own, 0, f, h)
        assert result[0] == move
        assert result[1].decided
        assert bool(result[1].watch) == (selected != "base")
        for args in unchanged(v, army(v, 13), f, h):
            a, state = player.step(*args)
            assert (rotate(a, args[1]), state) == result


def test_substitution_must_include_both_seats(monkeypatch):
    _, f, h, _, v, _ = case()
    monkeypatch.setattr(regroup_trial.match, "test_views", lambda *_: [1])
    with pytest.raises(ValueError, match="missing seat"):
        regroup_trial.verify(None, v, f, h, None, None)


def test_fixed_prefix_does_not_choose_from_future_events():
    own, f, h, _, _, m = case()
    a = redeploy_shadow.Resume(fake(m), h)
    for t, e in enumerate(h):
        assert a.step(own, e[0], f, h[:t], None) == (tuple(e[1:3]), None)
    assert a.step(own, 0, f, h, None) == (m, advance140.State())


def test_shelter_only_moves_the_endangered_officer_and_never_overrides_defence(
    monkeypatch,
):
    _, f, h, _w, v, m = case("11")
    offered = (41, 40)
    g = Guard(v, Evidence(v.history))
    assert interpose.shelter(v, offered, g) == {(41, 46)}
    assert not interpose.shelter(v, m, g)
    base = fake(offered)
    monkeypatch.setattr(interpose, "neural_prior", lambda *_: [0.1] * len(v.actions))
    bot = interpose.Shelter(base)
    for seed in (3, 4):
        for args in unchanged(v, army(v, seed), f, h):
            move, post = bot.step(*args)
            assert rotate(move, args[1]) == (41, 46)
            assert post == advance140.State()
            assert bot.step(*args, advance140.State(warned=True))[0] == rotate(
                offered, args[1]
            )
    assert not interpose.shelter(replace(v, quiet=60), offered, g)
    g.forced = True
    assert not interpose.shelter(v, offered, g)


def test_no_single_world_information_in_volunteer_summary():
    _, f, h, _, v, _ = case()
    b = army(v, 1)
    # Reconstruct only the initial public move. Neither arm has an own turn.
    stats = redeploy_shadow.tally(None, None, [(b, f, h[:1])])
    assert stats["games"] == stats["human_roles"] == 1
    assert all(isinstance(x, int) for x in stats.values())
    assert not set(stats) & {"events", "own", "board", "player", "id", "game"}


def test_repeat_referee_cannot_credit_a_replacement_or_changed_target():
    _, f, h, w, v, m = case("172")
    t = len(w.root.history)
    from junqi._engine import Game

    for seed in range(3):
        b = army(v, seed)
        game = Game(b, f)
        for e in h:
            assert game.step(tuple(e[1:3])) == e
        end = h + [game.step(m)]
        g = {"board": b, "first": f}
        assert not regroup_trial.trace(g, end, t, m, window=len(h) - t)
        result = regroup_trial.trace(g, end, t, m)
        assert result["ply"] == len(h)
        assert not result["former"]
        assert result["won"] == (end[-1][3] == 1)


def test_repeated_intervention_checks_only_when_due(monkeypatch):
    own, f, h, w, _, m = case()
    base = fake((39, 34))
    agent = regroup.Persistent(base, None, "camp")
    pending = regroup.State(decided=True, watch=w)

    def no_retry(*args):
        raise AssertionError("checked a different attack")

    monkeypatch.setattr(regroup, "assess", no_retry)
    assert agent.step(own, 0, f, h[:3], pending) == ((39, 34), pending)
    base.step = lambda *_: (m, advance140.State())
    monkeypatch.setattr(
        regroup, "assess", lambda *_: regroup.Renewal(frozenset(), 0.1, None)
    )
    assert agent.step(own, 0, f, h, pending) == (m, regroup.State(decided=True))


def test_123_same_attacker_switches_to_another_officer():
    x = json.loads(Path(__file__).with_name("redeploy_cases.json").read_text())["123"]
    f, h = x["first"], x["events"]
    v = reconstruct([0] * 30 + x["own"], 0, f, h)
    m, a = tuple(x["old"]), tuple(x["move"])
    g = Guard(v, Evidence(v.history))
    assert v.board[32] == v.board[39] == 7 and g.known[29] == {7, 8}
    assert interpose.intruders(g, m) == {29}
    assert a in interpose.shelter(v, m, g)
    assert interpose.linked(g, m, a) == {(29, 39)}
    for args in unchanged(v, army(v, 54), f, h):
        u = reconstruct(*args)
        assert interpose.linked(Guard(u, Evidence(u.history)), m, a) == {(29, 39)}
    g.possible[39] = 5
    assert not interpose.linked(g, m, a)


def test_123_filter_matches_the_destination_even_with_origin_indexed_counters(
    monkeypatch,
):
    x = json.loads(Path(__file__).with_name("redeploy_cases.json").read_text())["123"]
    v = reconstruct([0] * 30 + x["own"], 0, x["first"], x["events"])
    g = Guard(v, Evidence(v.history))
    unsafe, safe = (32, 37), (32, 38)
    assert 8 in g.known[36] and v.board[32] == 7
    for move in (unsafe, safe):
        b = after(g.possible, *move)
        b[36] = -8
        assert ((36, move[1]) in moves(b, 1)) == (move == unsafe)
        threats = interpose.attack_cost.counters(g, move)
        assert ((36, 32) in threats) == (move == unsafe)
        assert (36, move[1]) not in threats
    # Keep the subsequent flag screen from masking a broken capture filter.
    monkeypatch.setattr(
        interpose.pursuit, "screen", lambda v, m, options, **kwargs: set(options)
    )
    assert interpose.shelter(v, tuple(x["old"]), g) == {safe}


def test_trial_does_not_log_a_retry_cancelled_by_a_new_base_plan(monkeypatch):
    _, f, h, w, v, m = case()
    t = len(w.root.history)
    b = army(v, 42)
    g = {
        "board": b,
        "first": f,
        "group": "169",
        "game": 1,
        "side": 0,
        "score": 0,
        "events": h,
    }
    q = front_cover.Offer(w.attack, w.played, 0.7)
    item = {
        "t": t,
        "old": w.attack,
        "new": w.played,
        "risk": q.risk,
        "retreat": {"strike": 1},
    }
    monkeypatch.setattr(regroup_trial.riposte_report, "compare", lambda *_: (1, item))
    monkeypatch.setattr(regroup_trial, "trace", lambda *_: {"ply": len(h)})
    monkeypatch.setattr(regroup_trial, "verify", lambda *_: None)
    monkeypatch.setattr(front_cover, "offer", lambda *_: q)

    def cancelled(*args):
        raise AssertionError("assessed a cancelled watch")

    monkeypatch.setattr(regroup, "assess", cancelled)
    base = fake(m)

    def step(own, seat, first, events, state):
        k = len(events)
        if k == len(h):
            return m, advance140.State(warned=True)
        return (w.attack if k == t else tuple(h[k][1:3])), advance140.State()

    base.step = step
    monkeypatch.setattr(regroup_trial.games.ev.web, "player", base, raising=False)
    r = {"suffix": h[t:] + [[0, *m, 1, -1, -1]]}
    out = regroup_trial.run((g, r), model=None, mode="camp")
    assert out["once"] == out["follow"] == 1 and out["strike"]
    assert not {"retry", "still", "later", "second"} & out.keys()
