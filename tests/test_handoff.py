"""Public geometry, action provenance and paired policy evaluation."""

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from junqi._engine import coverage_status
from test_attack_cost import army, fake

from junqi.envs.game import private_setup, reconstruct, rotate
from junqi.models import handoff as model
from junqi.search import advance140, handoff
from junqi.search import handoff_follow as follow
from junqi.search import handoff_forecast as fc
from junqi.search.rescue import Defence
from junqi.search.tree import Simulation
from scripts import handoff_continue as reaction
from scripts import handoff_data as data
from scripts import handoff_features as features
from scripts import handoff_resample as resample
from scripts import handoff_score as score
from scripts import handoff_shadow as shadow
from scripts import handoff_trial as trial
from scripts import handoff_verify as verify
from scripts.branch_audit import unchanged


@pytest.fixture
def case():
    row = json.loads(Path(__file__).with_name("handoff_219.json").read_text())
    own = [0] * 30 + row["own"]
    first, h = row["first"], row["h"]
    return own, first, h, reconstruct(own, 0, first, h)


def test_new_rail_opening(case):
    own, f, h, v = case
    old = (34, 19)
    assert v.board[44] == 6 and v.board[19] == -13 and (44, 19) not in v.actions
    q = handoff.offer(v, old)
    assert q == handoff.Offer(old, (34, 38), (44,))
    assert handoff.lanes(v, old) == {(34, 38): (44,)}
    assert not handoff.shots(v.board, v.actions, 19)
    assert handoff.shots(v.board, (*v.actions, (44, 19)), 19) == {44}
    assert not handoff.lanes(replace(v, actions=(*v.actions, (44, 19))), old)
    assert not handoff.lanes(v, (44, 38))
    assert trial.possible(own, f, [*h, [0, *old]])
    t, view, proposal = next(features.offers(own, f, [*h, [0, *old]]))
    assert (t, view, proposal) == (11, v, q)


@pytest.mark.parametrize(
    "why", ["moved", "danger", "end", "screen", "defence", "concession"]
)
def test_no_change_under_constraints(case, why, monkeypatch):
    v = case[-1]
    if why == "moved":
        moved = list(v.moved)
        moved[19] = True
        v = replace(v, moved=tuple(moved))
    if why == "danger":
        monkeypatch.setattr(
            handoff,
            "Guard",
            lambda *_: SimpleNamespace(forced=False, probes=False, danger=True),
        )
    if why == "end":
        v = replace(v, quiet=60)
    if why == "screen":
        monkeypatch.setattr(handoff.pursuit, "screen", lambda *_: set())
    if why == "defence":
        monkeypatch.setattr(handoff.Defence, "check", lambda *_: set())
    if why == "concession":
        monkeypatch.setattr(handoff, "conceded", lambda *_: True)
    assert handoff.offer(v, (34, 19)) is None


def test_second_intervention_and_pending_are_blocked(case):
    own, f, h, _ = case
    base = fake((34, 19))
    bot = handoff.Player(base)
    m, post = bot.step(own, 0, f, h)
    assert m == (34, 38) and post.decided
    assert bot.step(own, 0, f, h, post) == ((34, 19), post)
    reject = handoff.Player(base, lambda *_: False)
    assert reject.step(own, 0, f, h) == ((34, 19), post)
    prior = advance140.State(warned=True)
    assert bot.step(own, 0, f, h, handoff.State(prior)) == ((34, 19), handoff.State())
    base.step = lambda *_: ((34, 19), prior)
    assert bot.step(own, 0, f, h) == ((34, 19), handoff.State(prior))


def test_alternate_seats_and_armies(case):
    _, f, h, v = case
    bot = handoff.Player(fake((34, 19)))
    boards = [army(v, k) for k in range(12)]
    assert len({b[19] for b in boards}) >= 3
    for b in boards:
        for args in unchanged(v, b, f, h):
            assert bot.step(*args) == (
                rotate((34, 38), args[1]),
                handoff.State(decided=True),
            )


def test_only_current_players_memory_reaches_search(case):
    _, _, _, v = case
    b = army(v, 11)
    s = Simulation(b, v.history)
    s.move((34, 38))
    opp = s.decision()
    assert opp.board[59 - 38] == -13

    def decide(own, seat, first, events):
        assert seat == 0 and first == 0
        assert own == private_setup(b, 1)[::-1]
        assert reconstruct(own, seat, first, events) == opp
        assert all(len(e) == 6 for e in events)
        return opp.actions[0], None

    assert fc.choose(SimpleNamespace(step=decide), opp, "search") == opp.actions[0]
    s.move(opp.actions[0])
    if not s.game.is_terminal():
        ours = s.decision()
        assert all(x >= 0 or x in (-12, -13) for x in ours.board)
        assert fc.choose(fake(ours.actions[0]), ours, "search") == ours.actions[0]


def test_unmasked_or_invalid_inputs_rejected(case):
    v = case[-1]
    b = list(v.board)
    b[19] = -2
    q = handoff.offer(v, (34, 19))
    with pytest.raises(ValueError, match="unmasked"):
        handoff.offer(replace(v, board=tuple(b)), q.old)
    with pytest.raises(ValueError, match="unmasked"):
        fc.forecast(None, replace(v, board=tuple(b)), q)
    with pytest.raises(ValueError, match="illegal"):
        handoff.lanes(v, (34, 34))
    with pytest.raises(ValueError, match="different handoff"):
        fc.forecast(None, v, replace(q, officers=(33,)))
    with pytest.raises(ValueError, match="unknown forecast"):
        fc.choose(None, v, "other")


def test_same_hypotheses_and_shared_public_choices(case, monkeypatch):
    v = case[-1]
    q = handoff.offer(v, (34, 19))
    base = fake(q.old)
    base.base = SimpleNamespace(nets=None)
    base.actor.search.outcome = None
    draws = [army(v, k) for k in range(3)]
    seen = []

    def sampler(actor, nets, view, *, count, seed):
        assert view == v and seed == 16731
        return draws * (count // 3)

    def choose(base, view, mode):
        assert -9 not in view.board
        seen.append(mode)
        return view.actions[0]

    monkeypatch.setattr(fc.paired_reserve, "sample", sampler)
    monkeypatch.setattr(fc, "choose", choose)
    monkeypatch.setattr(fc.horizon, "estimate", lambda net, sims: [0.5] * len(sims))
    x = fc.forecast(base, v, q)
    assert set(seen) == {"fast", "search", "tail"}
    assert x["search"] == x["fast"]
    assert x["search"]["value4"] == 0 == x["search"]["value12"]
    assert seen.count("search") <= 12
    monkeypatch.setattr(fc.paired_reserve, "sample", lambda *a, **k: draws)
    with pytest.raises(ValueError, match="missing"):
        fc.forecast(base, v, q)


def test_follow_requires_the_same_target_and_a_live_attacker(case):
    q = handoff.offer(case[-1], (34, 19))
    line = [[0, 34, 38, 0], [1, 30, 33, 3], [0, 44, 19, 1]]
    assert fc.outcome(q, line) == {
        "stay": 1,
        "follow": 1,
        "win": 1,
        "hold": 1,
        "counter": 0,
    }
    assert fc.outcome(q, [*line, [1, 14, 19, 3]])["hold"] == 0
    assert not fc.outcome(q, [line[0], [1, 19, 14, 0], line[2]])["follow"]
    assert not fc.outcome(q, [*line[:2], [0, 33, 19, 1]])["follow"]
    assert not fc.outcome(q, [*line[:2], [0, 44, 19, 3]])["win"]
    assert not fc.outcome(q, line[:1])["stay"]


def test_flag_clock_is_signed_and_uses_survival():
    flags = (58, 1)
    us = [0, 20, 6, 1]
    them = [1, 39, 53, 0]
    assert fc.race([us, them], flags) == pytest.approx(1 / 12)
    assert fc.race([[0, 20, 6, 3], them], flags) == pytest.approx(-11 / 12)
    assert fc.race([[0, 6, 1, 4]], flags) == 1
    assert fc.race([[1, 53, 58, 4]], flags) == -1
    assert fc.race([[0, 33, 38, 0]] * 12 + [us], flags) == 0


def sample(value):
    return {k: {f: value for f in model.FULL} for k in fc.NAMES}


def test_regularization_and_symmetry():
    a, b = sample(0), sample(1)
    heads = model.fit([(a, -1), (b, 1)])
    for name in model.MODELS:
        assert model.predict(heads, a, name) == pytest.approx(
            -model.predict(heads, b, name)
        )
        assert 0 < model.predict(heads, b, name) < 1
    assert all(model.decisions(heads, b).values())
    assert (
        model.decisions(heads, a)["all"] and not model.decisions(heads, a)["agreement"]
    )
    with pytest.raises(ValueError):
        model.fit([])
    with pytest.raises(ValueError):
        model.fit([(b, 1.5)])
    with pytest.raises(ValueError):
        model.fit([(sample(float("nan")), 0)])
    with pytest.raises(ValueError):
        fc.Learned(None, heads, mode="unknown")


def test_decision_thresholds_and_no_fit_on_new_games(case, monkeypatch):
    own, f, h, _ = case
    x = sample(0.5)
    heads = model.fit([(x, 0)])
    assert not model.decisions(heads, x)["search"]
    assert model.decisions(heads, x)["hold"]
    monkeypatch.setattr(fc, "forecast", lambda *_: x)
    agent = fc.Learned(fake((34, 19)), heads)
    assert agent.step(own, 0, f, h) == ((34, 19), handoff.State(decided=True))
    a = data.Record(("163", 1, 0, 11), 0, 1, x)
    b = data.Record(("165", 1, 0, 11), 1, 0, x)
    assert score.train([a, b], skip="163") == model.fit([(x, -1)])
    assert score.train([a, b], skip="165") == model.fit([(x, 1)])
    with pytest.raises(ValueError, match="test cohort"):
        score.train([replace(a, key=("167", 1, 0, 11))])


def test_validate_alignment_before_labelling(case, monkeypatch):
    _own, f, h, v = case
    q = handoff.offer(v, (34, 19))
    ref = {"group": "163", "game": 1, "side": 0, "first": f}
    g = dict(ref, board=army(v, 1), events=h + [[0, 34, 19, 3, -1, -1]], score=0)
    x = {"key": ["163", 1, 0, 11], "old": q.old, "move": q.move, "features": sample(0)}
    row = dict(
        ref, edits=[(11, q.old, q.move)], suffix=[[0, *q.move, 0, -1, -1]], score=1
    )
    monkeypatch.setattr(data.cost_trial, "line", lambda *_: (h + row["suffix"], 1))
    r, context = data.join(g, row, iter([x]))
    assert r.alternative == 1 and r.base == 0 and context == (v, f, h, q)
    with pytest.raises(ValueError, match="misaligned"):
        data.join(g, dict(row, side=1), iter([x]))
    with pytest.raises(ValueError, match="wrong forecast"):
        data.join(g, row, iter([dict(x, key=["163", 1, 0, 10])]))
    with pytest.raises(ValueError, match="wrong intervention"):
        data.join(g, dict(row, edits=[(11, q.old, (34, 36))]), iter([x]))
    with pytest.raises(ValueError, match="inconsistent"):
        data.join(g, ref, iter([x]))
    with pytest.raises(ValueError, match="inconsistent"):
        data.join(g, dict(row, edits=row["edits"] * 2), iter([x]))


def test_folds_include_unchanged_roles_and_exclude_same_opening():
    y = {"stay": 1, "follow": 1, "win": 1, "hold": 1, "counter": 0, "race": 0}
    x = sample(0.5)
    rows = []
    for group, a, b in (("163", 0, 1), ("164", 1, 0)):
        rows.append(data.Record((group, 1, 0, 11), a, b, x, y))
        rows.extend(
            data.Record((group, i // 2 + 1, i % 2), 0.5, 0.5) for i in range(1, 8)
        )
    r = score.report(rows)
    assert r["roles"] == 16
    assert r["policies"]["all"]["total"] == 8
    assert r["policies"]["search"]["total"] == 7
    assert r["policies"]["search"]["changes"] == 1
    assert r["calibration"]["search"]["win"]["mse"] == 0.25
    with pytest.raises(ValueError):
        score.report(rows[1:8])


def test_verification_rejects_reversed_selector(case, monkeypatch):
    _own, f, h, v = case
    m = (34, 19)
    q = handoff.offer(v, m)
    x = sample(0.5)
    heads = model.fit([(x, 1)])
    bot = fake(m)
    monkeypatch.setattr(verify.games.ev.web, "player", bot, raising=False)
    monkeypatch.setattr(fc, "forecast", lambda *_: x)
    monkeypatch.setattr(
        verify.match, "test_views", lambda *_: unchanged(v, army(v, 0), f, h)
    )
    job = (("167", 1, 0, 11), x, (v, f, h, q))
    reply = verify.verify(job, heads=heads)
    assert reply["use"] and len(reply["seconds"]) == 2
    monkeypatch.setattr(fc, "forecast", lambda *_: sample(0))
    with pytest.raises(ValueError, match="selector"):
        verify.verify(job, heads=heads)


def test_separate_labels_for_the_two_sides():
    q = handoff.Offer((34, 19), (34, 38), (44,))
    b = [0] * 60
    b[58], b[1] = 12, -12
    old = [[0, 34, 19, 3], [1, 39, 53, 0], [0, 5, 1, 4]]
    new = [[0, 34, 38, 0], [1, 30, 33, 3], [0, 44, 19, 1], [1, 53, 58, 4]]
    a = data.labels(b, old, new, q)
    assert (a["old_us_flag"], a["new_us_flag"]) == (1, 0)
    assert (a["old_them_flag"], a["new_them_flag"]) == (0, 1)
    assert a["win"] == a["hold"] == 1


def test_skip_unrelated_trajectories(case):
    own, f, h, v = case
    assert not trial.possible(own, f, h)
    assert not list(features.offers(own, f, h))
    with pytest.raises(ValueError):
        trial.possible(own, f, [[0, *v.actions[0], 0, -1, -1]])


def continuation(case):
    own, f, h, v = case
    q = handoff.offer(v, (34, 19))
    tail = [*h, [0, *q.move, 0, -1, -1], [1, 30, 33, 3, -1, -1]]
    return q, tail, reconstruct(own, 0, f, tail)


def test_short_budget_is_not_a_refutation(case, monkeypatch):
    q, _, v = continuation(case)
    raw, attack = (41, 36), (44, 19)
    d = Defence(v)
    assert not d.check([attack], 3, True)
    assert coverage_status(v.board, d.masks, v.quiet, attack, 3, 16000) is None
    assert coverage_status(v.board, d.masks, v.quiet, attack, 3, 1000000) is True
    assert follow.opportunity(v, q, raw) == ("quiet", attack)
    assert follow.opportunity(v, q, attack) == ("follow", None)
    monkeypatch.setattr(follow.pursuit, "extended_defence", lambda *_: False)
    assert follow.opportunity(v, q, raw) == ("unsafe", None)


@pytest.mark.parametrize("votes", [5, 6, 12])
def test_second_decision_observes_reply_once_in_each_seat(case, votes, monkeypatch):
    own, f, h, v = case
    q, tail, u = continuation(case)
    base = fake(q.old)

    def act(own, seat, first, history, pending):
        return rotate(
            q.old if len(history) == len(h) else (41, 36), seat
        ), advance140.State()

    base.step = act
    agent = follow.Finish(base)
    new, pending = agent.step(own, 0, f, h)
    assert (new, pending) == (q.move, follow.Pending(v, q))
    calls = []

    def observe(base, view, m):
        assert view == u and m == (44, 19)
        calls.append(view)
        return votes

    monkeypatch.setattr(follow, "wins", observe)
    for args in unchanged(u, army(u, 4), f, tail):
        m, post = agent.step(*args, pending)
        assert m == rotate((44, 19) if votes >= 6 else (41, 36), args[1])
        assert post == handoff.State(decided=True)
        assert agent.step(*args, post)[0] == rotate((41, 36), args[1])
    assert len(calls) == 2
    with pytest.raises(ValueError, match="stale"):
        agent.step(own, 0, f, h, pending)
    with pytest.raises(ValueError, match="stale"):
        agent.step(own, 0, f, tail, follow.Pending(v, replace(q, officers=(33,))))


def test_no_second_commitment_after_the_target_moves(case):
    own, f, h, v = case
    q = handoff.offer(v, (34, 19))
    after = reconstruct(
        own, 0, f, [*h, [0, *q.move, 0, -1, -1], [1, 19, 34, 0, -1, -1]]
    )
    assert follow.opportunity(after, q, after.actions[0]) == ("depart", None)
    with pytest.raises(ValueError, match="illegal second"):
        follow.opportunity(after, q, (19, 19))


def test_counterfactual_capture_odds_are_drawn_after_reply(case, monkeypatch):
    q, _, v = continuation(case)
    b = fake(q.old)
    b.base = SimpleNamespace(nets=None)
    boards = [army(v, t) for t in range(12)]

    def sample_reply(actor, nets, view, *, count, seed):
        assert view == v and (count, seed) == (12, 16743)
        return boards

    monkeypatch.setattr(follow.paired_reserve, "sample", sample_reply)
    assert follow.wins(b, v, (44, 19)) == sum(-w[19] < 6 for w in boards)
    boards.pop()
    with pytest.raises(ValueError, match="missing draws"):
        follow.wins(b, v, (44, 19))


def test_reaction_is_scored_on_the_same_square():
    win = [0, 44, 19, 1]
    trade = [1, 14, 19, 3]
    assert resample.response([win, trade]) == (1, 1)
    assert resample.response([win, [1, 39, 19, 2]]) == (1, 0)
    assert resample.response([win, [1, 39, 34, 1]]) == (1, 0)
    assert resample.response([[0, 44, 19, 3], trade]) == (0, 0)
    assert resample.response([win]) == (1, 0)


def test_reaction_cases_cannot_be_reordered_or_truncated(tmp_path, monkeypatch):
    monkeypatch.setattr(resample, "CASES", (("163", 65, 0),))
    monkeypatch.setattr(resample, "COUNT", 2)
    p = tmp_path / "rows"
    row = {"key": ["163", 65, 0], "i": 0, "one": 0, "finish": 1, "hit": 1, "lost": 1}
    p.write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError):
        resample.report(p)
    p.write_text(p.read_text() * 2)
    with pytest.raises(ValueError, match="wrong pilot"):
        resample.report(p)
    p.write_text(json.dumps(row) + "\n" + json.dumps(dict(row, i=1)) + "\n")
    resample.report(p)


def test_shadow_returns_counts_only_and_replays_only_the_past(case, monkeypatch):
    own, f, h, v = case
    old = (34, 19)
    q = handoff.offer(v, old)
    prefix = [*h, [0, *old, 3, -1, -1]]
    # Unrelated earlier decisions may contain other geometric opportunities.
    visited = []
    base = fake(old)

    def choose(o, seat, first, history, *_):
        assert o == own and f == first and seat == 0
        assert history == prefix[: len(history)] and len(history) <= len(h)
        visited.append(len(history))
        return tuple(prefix[len(history)][1:3]), advance140.State()

    base.step = choose
    monkeypatch.setattr(shadow.match, "test_views", lambda v, f, h: [(own, 0, f, h)])
    result = shadow.tally(base, [(army(v, 0), f, prefix)])
    assert len(h) in visited and result["games"] == 1
    assert result["offers"] >= 1 and result["archived_offer"] >= 1 and q
    assert all(isinstance(x, int) for x in result.values())


@pytest.mark.parametrize(
    "ranks,expected",
    [
        (set(), (False, False)),
        ({5}, (False, False)),
        ({6}, (True, False)),
        ({5, 10}, (True, True)),
    ],
)
def test_last_mover_can_hurt_another_officer(monkeypatch, ranks, expected):
    board = [0] * 60
    board[44], board[24], board[14] = 6, -2, 7
    board[19] = -5 if ranks else 0
    known = {19: ranks} if ranks else {}
    v = SimpleNamespace(history=[(1, 18, 19)])
    g = SimpleNamespace(known=known, possible=board)
    monkeypatch.setattr(reaction, "Guard", lambda *_: g)
    monkeypatch.setattr(reaction, "Evidence", lambda *_: None)
    assert reaction.pressure(v, (14, 13), (44, 24)) == expected
    assert board[44] == 6 and board[24] == -2


def test_certain_commander_exchange_survives_rotation_and_resampling(case):
    row = json.loads(Path(__file__).with_name("handoff_203.json").read_text())
    own, f, h = [0] * 30 + row["own"], row["first"], row["h"]
    v = reconstruct(own, 0, f, h)
    old = (35, 25)
    q = handoff.offer(v, old)
    assert q == handoff.Offer(old, (35, 36), (40,))
    assert v.board[25] == -13 and v.board[40] == 7
    assert v.history[-2][1:5] == (30, 25, 2, 8)
    assert not handoff.contest(v, q)
    agent = handoff.Player(fake(old), handoff.contest)
    for k in range(12):
        b = army(v, k)
        assert b[25] == -9
        for args in unchanged(v, b, f, h):
            move, state = agent.step(*args)
            assert rotate(move, args[1]) == old and state == handoff.State(decided=True)
    other = case[-1]
    assert handoff.contest(other, handoff.offer(other, (34, 19)))
