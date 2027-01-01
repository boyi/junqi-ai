"""Decision-time inputs, sample substitution and referee accounting."""

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from junqi._engine import Game
from test_attack_cost import army, fake

from junqi.envs.game import reconstruct, rotate
from junqi.models import riposte as model
from junqi.search import advance140, crossfire, divert, riposte
from junqi.search import front_cover as front
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard
from junqi.search.handoff import State
from scripts import riposte_audit as audit
from scripts import riposte_compare as compare
from scripts import riposte_fit as fit
from scripts import riposte_report as report
from scripts import riposte_shadow as shadow
from scripts import riposte_trial as trial
from scripts.branch_audit import unchanged

ATTACK = (32, 27)
CAMP = (32, 36)
OFFER = front.Offer(ATTACK, CAMP, 0.7)


def case(name="30"):
    row = json.loads(Path(__file__).with_name("riposte_cases.json").read_text())[name]
    own = [0] * 30 + row["own"]
    f, h = row["first"], row["h"]
    return own, f, h, reconstruct(own, 0, f, h)


def observed(v):
    e = Evidence(v.history)
    g = Guard(v, e)
    rows = {x: {r: 1 / len(rs) for r in rs} for x, rs in g.known.items()}
    return riposte.pressure(v, g, e, ATTACK, rows), g


def test_same_attack_and_reply_can_have_different_cost():
    a, b = (case(name)[-1] for name in ("30", "32"))
    assert a.history[-1] == b.history[-1]
    assert a.board[29] == 8 and not b.board[29]
    assert (23, 29) in crossfire.shared(a, OFFER)
    assert not crossfire.shared(b, OFFER)
    for v in (a, b):
        assert front.eligible(v.board, v.moved, ATTACK)
        assert front.routes(v, ATTACK) == [CAMP, (32, 38)]
        x, g = observed(v)
        assert x["same_last"] and x["same_last_bomb"] > 0
        assert x["same_any"] >= x["same_max"]
        assert 10 in g.known[23] and v.board[23] == -13
        assert riposte.alternatives(v, ATTACK) == ([], [])


def test_marginals_respect_public_support_and_inventory(monkeypatch):
    v = case()[-1]
    e = Evidence(v.history)
    g = Guard(v, e)
    bad = torch.zeros(25, 12)
    bad[:, 10] = 1
    monkeypatch.setattr(riposte, "posterior", lambda *args: bad)
    rows = riposte.belief(fake(ATTACK).actor.search, v, e, g.known)
    assert 11 not in rows[23]
    assert set(rows) == set(g.known)
    for x, row in rows.items():
        assert set(row) == g.known[x] and sum(row.values()) == pytest.approx(1.0)


def test_attacker_types_and_turning_routes(monkeypatch):
    b = [0] * 60
    b[32], b[27], b[10], b[29] = 7, -1, -1, 8
    g = SimpleNamespace(possible=b, known={10: {1, 8, 10}})
    monkeypatch.setattr(riposte, "moves", lambda *args: [(10, 27), (10, 29)])
    monkeypatch.setattr(riposte, "turns", lambda x, j, occ: j == 29)
    assert list(riposte.challenges(g, ATTACK)) == [(10, 27, {8, 10})]
    g.known[10] = {1, 5}
    assert not list(riposte.challenges(g, ATTACK))


@pytest.mark.parametrize("rank", [10, 11, 12])
def test_mines_bombs_flags_are_not_officers(rank):
    b = [0] * 60
    b[32], b[27], b[39] = 7, -4, rank
    h = [[0, 32, 27, 1], [1, 29, 39, 3]]
    assert not audit.labels(b, h, 0)["other"]
    b[39] = 8
    assert audit.labels(b, h, 0)["other"]
    h[0][3] = 2
    assert not audit.labels(b, h, 0)["other"]


def test_low_capture_needs_survival_and_no_compensation():
    b = [0] * 60
    b[32], b[27], b[23] = 7, -3, -10
    h = [[1, 22, 23, 0], [0, 32, 27, 1], [1, 23, 27, 3]]
    y = audit.labels(b, h, 1)
    assert all(y[k] for k in ("bad", "bomb", "last", "same", "small", "dead"))
    assert not y["other"] and not y["paid"]
    b[23] = -8
    h[-1][-1] = 1
    h.append([0, 28, 27, 3])
    z = audit.labels(b, h, 1)
    assert z["same"] and z["paid"] and not z["bad"] and not z["bomb"]
    assert audit.labels(b, h[:2], 1)["held"]
    h[1][-1] = 3
    assert not audit.labels(b, h, 1)["same"]


def examples():
    return [
        (
            "163",
            {
                "win": 1,
                "low": 0.75,
                "same_n": 1,
                "away_n": 1,
                "rank": 7 + i,
                "same_last": i,
            },
            {"bad": bool(i), "same": bool(i), "other": not i},
        )
        for i in (0, 1)
    ] * 10


def test_separate_risks_without_future_inputs():
    rows = examples()
    full = model.fit(rows)
    reduced = model.fit(rows, recent=False)
    x, y = rows[0][1], rows[1][1]
    assert "same_last" in full["names"] and "same_last" not in reduced["names"]
    assert model.predict(full, x) < 0.5 < model.predict(full, y)
    assert model.predict(full, x, "other") > model.predict(full, y, "other")
    assert model.predict(full, dict(y, low=0)) == 0
    assert model.predict(full, dict(y, same_n=0), "same") == 0
    assert model.predict(full, dict(x, away_n=0), "other") == 0
    assert model.predict(full, dict(x, actual=1)) == model.predict(full, x)
    with pytest.raises(ValueError, match="invalid features"):
        model.predict(full, dict(x, rank=float("nan")))
    with pytest.raises(ValueError, match="support"):
        model.fit([*rows, ("163", dict(y, same_n=0), rows[1][2])])
    with pytest.raises(ValueError, match="classes"):
        model.fit(rows[:1])


@pytest.mark.parametrize("group", ["167", "167b", "168"])
def test_forbid_validation_or_test_in_fit(group):
    rows = examples()
    with pytest.raises(ValueError, match="training"):
        model.fit([*rows, (group, *rows[0][1:])])


def test_bad_groups_missing_rows_and_duplicates_rejected(tmp_path, monkeypatch):
    path = tmp_path / "scan"
    monkeypatch.setitem(fit.SCHEDULE, "toy", (0, 1))

    def save(rows):
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))

    expected = [{"key": ["toy", k, s], "rows": []} for k in range(1, 5) for s in (0, 1)]
    save(expected)
    assert list(fit.read(path, ("toy",))) == expected
    for invalid in [
        expected[:-1],
        expected + [expected[0]],
        expected[::-1],
        [dict(expected[0], rows=[{"t": 2}] * 2), *expected[1:]],
    ]:
        save(invalid)
        with pytest.raises(ValueError):
            list(fit.read(path, ("toy",)))


def fix(monkeypatch):
    base = fake(ATTACK)
    monkeypatch.setattr(front.riposte, "features", lambda _, v, m: observed(v))
    monkeypatch.setattr(front, "predict", lambda *_: 0.7)
    monkeypatch.setattr(
        front, "neural_prior", lambda actor, v: [int(a == CAMP) for a in v.actions]
    )
    return base


def test_private_view_rotation_and_no_second_override(monkeypatch):
    own, f, h, v = case()
    base = fix(monkeypatch)
    agent = front.Player(base, None)
    assert front.offer(base, None, v, ATTACK) == OFFER
    boards = [army(v, k) for k in range(12)]
    assert len({b[22] for b in boards}) >= 2
    for b in boards:
        for args in unchanged(v, b, f, h):
            m, z = agent.step(*args)
            assert rotate(m, args[1]) == CAMP and z == State(decided=True)
            assert rotate(agent.step(*args, z)[0], args[1]) == ATTACK
    pending = advance140.State(warned=True)
    assert agent.step(own, 0, f, h, State(pending))[0] == ATTACK
    base.step = lambda *a: (ATTACK, pending)
    assert agent.step(own, 0, f, h) == (ATTACK, State(pending))


@pytest.mark.parametrize(
    "reason", ["low", "moved", "quiet", "concede", "forced", "unsafe"]
)
def test_no_camp_after_veto(monkeypatch, reason):
    v = case()[-1]
    base = fix(monkeypatch)
    if reason == "low":
        monkeypatch.setattr(front, "predict", lambda *_: 0.599)
    if reason == "moved":
        flags = list(v.moved)
        flags[27] = True
        v = replace(v, moved=tuple(flags))
    if reason == "quiet":
        v = replace(v, quiet=60)
    if reason == "concede":
        monkeypatch.setattr(front, "conceded", lambda *_: True)
    if reason == "forced":
        monkeypatch.setattr(
            front.riposte, "features", lambda *args: ({}, SimpleNamespace(probes=True))
        )
    if reason == "unsafe":

        def screen(v, m, actions, *, require_three):
            assert require_three
            return set()

        monkeypatch.setattr(front.pursuit, "screen", screen)
    assert not front.offer(base, None, v, ATTACK)


def test_reject_hidden_or_illegal_input():
    v = case()[-1]
    b = list(v.board)
    b[27] = -3
    raw = replace(v, board=tuple(b))
    with pytest.raises(ValueError, match="unmasked"):
        riposte.features(None, raw, ATTACK)
    with pytest.raises(ValueError, match="unmasked"):
        crossfire.forecast(None, raw, OFFER)
    with pytest.raises(ValueError, match="illegal"):
        front.offer(None, None, v, (32, 32))


def test_zero_sum_stock_and_sign():
    assert crossfire.inventory([9, 8, 7, 10, 6, -9, -6, -11]) == (3, 2, 1)
    assert crossfire.inventory([-9, -8, -7, -10, -6, 9, 6, 11]) == (1, -2, -1)
    assert crossfire.diff([3, 1] * 12) == -2
    with pytest.raises(ValueError, match="unpaired"):
        crossfire.diff([1, 2] * 11)


def signals():
    return {"shared": 2, "ours2": 1, "senior12": 1, "bomb12": -1, "value": 0}


def test_no_retreat_for_an_equal_trade_or_tied_value():
    z = signals()
    choices = crossfire.choices(z)
    assert set(choices) == set(crossfire.MODES)
    assert {k for k, b in choices.items() if b} == {"camp", "save"}
    assert all(crossfire.choices(dict(z, shared=0, bomb12=0, value=0.01)).values())
    with pytest.raises(ValueError):
        crossfire.Player(None, None, "unknown")


def test_paired_simulation_is_keyed_by_masked_view(monkeypatch):
    v = case()[-1]
    b = army(v, 19)
    base = fake(ATTACK)
    base.base = SimpleNamespace(nets=None)
    base.actor.search.outcome = None
    seen = []

    def choose(agent, u, mode):
        assert all(x >= 0 or x in (-12, -13) for x in u.board)
        assert agent == base and (u, mode) not in seen
        seen.append((u, mode))
        return u.actions[0]

    monkeypatch.setattr(crossfire.handoff_forecast, "choose", choose)
    monkeypatch.setattr(
        crossfire.horizon, "estimate", lambda _, sims: [0.25, 0.75] * (len(sims) // 2)
    )
    boards = [b] * 12
    monkeypatch.setattr(crossfire.paired_reserve, "sample", lambda *a, **k: boards)
    z = crossfire.forecast(base, v, OFFER)
    assert z["value"] == 0.5 and z["shared"] == 2
    assert len([u for u, m in seen if m == "search"]) == 2
    boards.pop()
    with pytest.raises(ValueError, match="missing"):
        crossfire.forecast(base, v, OFFER)


@pytest.mark.parametrize(
    "mode,expected",
    [("camp", CAMP), ("balance", ATTACK), ("crossfire", ATTACK), ("save", CAMP)],
)
def test_rejected_attack_does_not_reopen_opportunity(monkeypatch, mode, expected):
    own, f, h, _v = case()
    base = fix(monkeypatch)
    monkeypatch.setattr(crossfire, "forecast", lambda *_: signals())
    player = crossfire.Player(base, None, mode)
    assert player.step(own, 0, f, h) == (expected, State(decided=True))
    assert player.step(own, 0, f, h, State(decided=True))[0] == ATTACK


def test_screen_reconstructs_only_the_decision_prefix(monkeypatch):
    own, f, h, v = case()
    base = fix(monkeypatch)
    assert trial.possible(base, None, own, f, [*h, [0, *ATTACK, 1, -1, -1]])
    record = trial.Record(base, None)
    assert record.step(own, 0, f, h)[0] == CAMP and record.selected == (2, OFFER)
    with pytest.raises(ValueError, match="repeated"):
        record.change(v, OFFER)


def test_score_aligns_all_unchanged_games_and_refuses_wrong_forecast(monkeypatch):
    row = {"key": ["168", 1, 0, 0], "t": 2, "old": ATTACK, "new": CAMP}
    pairs = [({"score": 0}, row)] + [({"score": 0.5}, None)] * 15

    def label(g, r):
        return (1, r) if r else (0.5, None)

    monkeypatch.setattr(compare.riposte_report, "compare", label)
    forecast = {
        "key": row["key"],
        "t": 2,
        "attack": ATTACK,
        "camp": CAMP,
        "z": signals(),
    }
    result = compare.evaluate(pairs, iter([forecast]))
    assert result["roles"] == 16
    assert result["policies"]["camp"]["effect"]["diff"] == 1
    assert result["policies"]["balance"]["effect"]["diff"] == 0
    for wrong in ([], [dict(forecast, t=1)], [forecast] * 2):
        with pytest.raises(ValueError, match="forecast"):
            compare.evaluate(pairs, iter(wrong))


def test_actor_disagreement_across_seats_is_detected(monkeypatch):
    own, f, h, v = case()
    base = fix(monkeypatch)
    monkeypatch.setattr(compare.games.ev.web, "player", base, raising=False)
    monkeypatch.setattr(
        compare.match, "test_views", lambda *args: unchanged(v, army(v, 1), f, h)
    )
    values = iter([signals(), signals(), dict(signals(), shared=0)])
    monkeypatch.setattr(crossfire, "forecast", lambda *_: next(values))
    with pytest.raises(ValueError, match="different selectors"):
        compare.run((["168", 1, 0, f], own, f, h, ATTACK, CAMP), model=None)


def test_actual_report_tracks_survival_and_checks_the_whole_suffix():
    _, f, h, v = case()
    b = army(v, 1)

    def play(m):
        env = Game(b, f)
        for e in h:
            assert env.step(tuple(e[1:3])) == e
        line = [*h, env.step(m)]
        while not env.is_terminal():
            line.append(env.step(tuple(env.get_legal_actions()[0])))
        return line, (env.get_rewards()[0] + 1) / 2

    a, x = play(ATTACK)
    c, y = play(CAMP)
    key = {"group": "168", "game": 1, "side": 0, "first": f}
    g = dict(key, events=a, board=b, score=x)
    r = dict(
        key,
        edits=[[2, list(ATTACK), list(CAMP)]],
        suffix=c[2:],
        score=y,
        risk=0.7,
        seconds=0.3,
    )
    score, info = report.compare(g, r)
    assert (
        score == y
        and info["original"]["strike"] == 1
        and info["original"]["strike_same"] == info["actual"]["same"]
        and info["original"]["strike_bad"] == info["actual"]["bad"]
        and info["retreat"]["alive2"] == 1
    )
    with pytest.raises(ValueError):
        report.compare(g, dict(r, score=y + 1))
    with pytest.raises(ValueError):
        report.compare(g, dict(r, risk=0.59))
    with pytest.raises(ValueError):
        report.compare(g, dict(r, game=2))


def test_human_forecast_totals_are_aggregate_only(monkeypatch):
    own, f, h, v = case()
    b = army(v, 2)
    base = fix(monkeypatch)
    monkeypatch.setattr(shadow, "predict", lambda *args: 0.7)
    monkeypatch.setattr(shadow.match, "test_views", lambda v, f, h: [(own, 0, f, h)])
    env = Game(b, f)
    for e in h:
        env.step(tuple(e[1:3]))
    total = shadow.tally(base, None, [(b, f, [*h, env.step(ATTACK)])])
    assert set(total) == {"computer", "human"}
    assert total["computer"]["attacks"] == 2
    assert total["human"]["attacks"] == 0
    assert all(
        isinstance(v, (int, float)) for stats in total.values() for v in stats.values()
    )


def test_diversion_needs_a_different_target_and_a_clear_chance():
    b = [0] * 60
    b[31:36] = [3, 7, 1, 10, 6]
    b[25:30] = [-13] * 5
    actions = ((31, 25), (31, 26), (31, 27), ATTACK, (33, 26), (34, 28), (35, 29))
    v = SimpleNamespace(board=b, actions=actions)
    rows = {j: {2: 0.5, 6: 0.5} for j in range(25, 30)}
    rows[26] = {2: 0.49, 3: 0.51}
    assert divert.alternatives(v, OFFER, rows) == [(31, 25), (35, 29)]
    b[29] = -12
    assert divert.alternatives(v, OFFER, rows) == [(31, 25)]


def test_diversion_still_requires_three_defensive_turns(monkeypatch):
    v = case()[-1]
    bot = divert.Player(fake(ATTACK), None)
    monkeypatch.setattr(divert.riposte, "belief", lambda *a: {})
    options = [
        a
        for a in v.actions
        if a[1] != ATTACK[1] and v.board[a[1]] == -13 and 2 <= v.board[a[0]] <= 6
    ]
    assert options
    monkeypatch.setattr(divert, "alternatives", lambda *args: options)

    def screen(v, m, candidates, *, require_three):
        assert require_three and m == ATTACK and candidates == options
        return set()

    monkeypatch.setattr(divert.pursuit, "screen", screen)
    assert bot.change(v, OFFER) == ATTACK
    monkeypatch.setattr(divert.pursuit, "screen", lambda *a, **k: set(options))
    monkeypatch.setattr(
        divert,
        "neural_prior",
        lambda actor, v: [int(a == options[-1]) for a in v.actions],
    )
    assert bot.change(v, OFFER) == options[-1]


def test_matched_advantage_and_training_boundary(monkeypatch):
    def row(d):
        return {
            "key": ["167", 1, 0, 0],
            "base": 0.5,
            "score": 0.5 + d / 2,
            "z": {k: float(k == "value") * d for k in crossfire.SIGNALS},
        }

    rows = [row(-1), row(-0.5), row(0), row(0.5), row(1)] * 8
    weights = crossfire.learn(rows)
    assert crossfire.prefer(weights, row(1)["z"])
    assert not crossfire.prefer(weights, row(-1)["z"])
    with pytest.raises(ValueError, match="training"):
        crossfire.learn(rows + [dict(row(0), key=["168", 1, 0, 0])])
    own, f, h, _v = case()
    agent = crossfire.Learned(fix(monkeypatch), None, weights)
    for d, expected in ((1, CAMP), (-1, ATTACK)):
        z = row(d)["z"]
        monkeypatch.setattr(crossfire, "forecast", lambda *args, z=z: z)
        assert agent.step(own, 0, f, h) == (expected, State(decided=True))
