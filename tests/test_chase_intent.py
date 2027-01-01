"""Masking, move provenance and matched comparisons for chase forecasts."""

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_attack_cost import army, chase_case, fake, position

from junqi.envs.game import private_setup, reconstruct, rotate
from junqi.search import advance140, pursuit_trap
from junqi.search import chase_intent as intent
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard
from scripts import chase_forecast, chase_trial, cost_stress
from scripts.branch_audit import unchanged


def position18():
    case = json.loads(Path(__file__).with_name("chase_optional.json").read_text())
    own, _, first, h = cost_stress.inputs(case)
    v = reconstruct(own, 0, first, h)
    return v, first, h, tuple(case["old"]), tuple(case["new"])


def base_for(step):
    return SimpleNamespace(base=SimpleNamespace(nets=None), actor=None, step=step)


def test_forecast_only_gives_the_opponent_its_own_ranks(monkeypatch):
    v, f, h, m, _ = position18()
    forcing = pursuit_trap.traps(Guard(v, Evidence(v.history)), m)
    assert forcing == {(51, 50), (51, 46)}
    draws = [army(v, i) for i in range(intent.DRAWS)]
    monkeypatch.setattr(intent.paired_reserve, "sample", lambda *a, **kw: draws)
    seen = []

    def act(own, side, first, public):
        assert first == f and side == 1
        assert own == private_setup(draws[len(seen)], 1)
        assert [list(e) for e in public] == h + [[0, *m, 0, -1, -1]]
        u = reconstruct(own, side, first, public)
        assert all(x >= 0 or x in (-12, -13) for x in u.board)
        assert rotate((51, 50), 1) in u.actions
        seen.append(own)
        return (51, 50), None

    for seed in range(2):
        for args in unchanged(v, army(v, seed), f, h):
            seen.clear()
            assert (
                intent.votes(base_for(act), reconstruct(*args), m, forcing)
                == intent.DRAWS
            )
            assert len(seen) == intent.DRAWS


@pytest.mark.parametrize("agreement", [0, 1, 2, 8])
def test_probe_counts_distinct_turns_with_no_lookahead(monkeypatch, agreement):
    v, f, h, _, _ = position18()
    draws = [army(v, i) for i in range(intent.REPLICAS)]
    monkeypatch.setattr(intent.paired_reserve, "sample", lambda *a, **kw: draws)
    times = [i for i, e in enumerate(h) if e[0]][-8:][::-1]
    calls = []

    def step(own, side, first, events):
        i = len(events)
        assert i in times and first == f and side == 1
        assert [list(e) for e in events] == h[:i]
        assert own in [private_setup(b, 1) for b in draws]
        calls.append(i)
        played = tuple(h[i][1:3])
        actions = reconstruct(own, side, first, events).actions
        if times.index(i) < agreement:
            return played, None
        return next(rotate(m, side) for m in actions if rotate(m, side) != played), None

    assert intent.agreements(base_for(step), v) == agreement
    assert set(calls) == set(times)
    assert len(calls) == agreement + (8 - agreement) * intent.REPLICAS
    calls.clear()
    assert intent.agreements(base_for(step), v, stop=2) == min(agreement, 2)
    if agreement >= 2:
        assert calls == times[:2]


@pytest.mark.parametrize("invalid", ["mask", "move", "forcing", "samples", "history"])
def test_reject_inconsistent_simulation(monkeypatch, invalid):
    v, _, _, m, _ = position18()
    b = army(v, 0)
    moves = {(51, 50)}
    base = base_for(None)
    if invalid == "mask":
        board = list(v.board)
        board[board.index(-13)] = -2
        v = replace(v, board=tuple(board))
        with pytest.raises(ValueError, match="unmasked"):
            intent.agreements(base, v)
    if invalid == "history":
        v = replace(v, quiet=v.quiet + 1)
    if invalid == "move":
        m = (0, 0)
    if invalid == "forcing":
        moves = set()
    monkeypatch.setattr(
        intent.paired_reserve,
        "sample",
        lambda *a, count, **kw: [b] * (count - int(invalid == "samples")),
    )
    with pytest.raises(ValueError):
        intent.votes(base, v, m, moves)
    if invalid in ("samples", "history"):
        with pytest.raises(ValueError):
            intent.agreements(base, v)


@pytest.mark.parametrize("n", [0, 1, 5, 6, 12])
def test_thresholds_and_seats(monkeypatch, n):
    v, f, h, old, defence = position18()
    base = fake(old)
    monkeypatch.setattr(
        pursuit_trap,
        "neural_prior",
        lambda a, u: [float(m == defence) for m in u.actions],
    )
    monkeypatch.setattr(intent, "votes", lambda *_: n)
    monkeypatch.setattr(intent, "agreements", lambda *a, **kw: 2)
    for args in unchanged(v, army(v, 23), f, h):
        for cls, take in (
            (intent.Hold, False),
            (intent.Player, n > 0),
            (intent.Half, n >= 6),
            (intent.Adaptive, n > 0),
        ):
            assert cls(base).step(*args) == (
                rotate(defence if take else old, args[1]),
                advance140.State(),
            )


def test_reverse_screen_and_direct_rescue_take_priority(monkeypatch):
    v, _, _, m, defence = position18()
    g = Guard(v, Evidence(v.history))
    monkeypatch.setattr(intent, "can_wait", lambda *_: False)
    assert intent.Hold(fake(m)).choose(v, g, m, [defence]) == defence
    assert intent.Direct(fake(m)).choose(v, g, m, [defence]) is None
    v, _, _, m, defence = position("163b-1")
    g = Guard(v, Evidence(v.history))
    for cls in chase_trial.POLICIES.values():
        assert cls(fake(m)).choose(v, g, m, [defence]) == intent.attack_cost.select(
            v, g, m, [defence]
        )


@pytest.mark.parametrize("k", [0, 1, 2, 3])
def test_unfamiliar_opponent_changes_plan_even_for_zero_votes(monkeypatch, k):
    v, _, _, old, a = chase_case()
    g = Guard(v, Evidence(v.history))
    monkeypatch.setattr(intent, "agreements", lambda *args, **kw: k)
    monkeypatch.setattr(intent.exit_cost, "follow", lambda base, u, m, reply: m == a)
    assert intent.Adaptive(fake(old)).choose(v, g, old, [a]) == (a if k < 2 else None)


def test_no_override_of_active_plan():
    v, f, h, m, _ = position18()
    base = fake(m)
    before = advance140.State(early=True)
    for cls in chase_trial.POLICIES.values():
        args = next(unchanged(v, army(v, 4), f, h))
        assert cls(base).step(*args, before) == (m, advance140.State())
        base.step = lambda *_: (m, before)
        assert cls(base).step(*args) == (m, before)
        base = fake(m)


def test_trace_remembers_a_veto_and_checks_all_decisions(monkeypatch):
    v, _, _, m, a = position18()
    g = Guard(v, Evidence(v.history))
    seen = {}
    player = chase_trial.tracked(intent.Hold, seen)(fake(m))
    assert player.choose(v, g, m, (a,)) is None
    assert len(seen) == 1 and chase_trial.agrees(intent.Hold(fake(m)), seen)
    monkeypatch.setattr(intent, "votes", lambda *_: 3)
    assert not chase_trial.agrees(intent.Player(fake(m)), seen)
    assert chase_trial.agrees(intent.Half(fake(m)), seen)


def test_probabilities_are_aggregated_over_the_chase_set(monkeypatch):
    v, _, _, m, _ = position18()
    options = SimpleNamespace(actions=((51, 50), (51, 46), (1, 2)))
    monkeypatch.setattr(intent.aftermath, "encode", lambda *_: options)
    monkeypatch.setattr(
        intent.model, "estimate", lambda *_: {"prob": [0.5, 0.25, 0.25]}
    )
    assert intent.probability(None, None, v, m, {(51, 50), (51, 46)}) == 0.75


def test_forecast_counts_delayed_separately():
    rows = [
        {
            "played": bool(i),
            "delayed": not i,
            "combat": False,
            "taken_next": False,
            "votes": 6,
            "learned": float(i),
        }
        for i in (0, 1)
    ]
    r = chase_forecast.stats(rows)
    assert r["played"] == r["delayed"] == 1
    assert r["sample"] == (1.0, 0.25) and r["learned"] == (1.0, 0.0)
    assert chase_forecast.stats([]) == {"n": 0}


def test_no_individual_human_forecast_files(tmp_path):
    out = tmp_path / "private"
    with pytest.raises(ValueError, match="aggregate"):
        chase_forecast.run(out, [tmp_path], None, 1, "human", False)
    assert not out.exists()


def test_scores_check_first_difference():
    from scripts.chase_scores import fork

    h = [[1, 1, 2, 0], [0, 5, 9, 0]]
    assert fork(h, h) is None
    assert fork(h, [h[0], [0, 5, 10, 0]]) == 1
    for bad in (h[:1], [h[0], [0, 5, 10, 1]], [[1, 1, 7, 0]]):
        with pytest.raises(ValueError, match="quiet friendly"):
            fork(h, bad)


@pytest.mark.parametrize("separate,expected_calls", [(True, 6), (False, 2)])
def test_shared_trace_has_same_outputs_as_independent_calls(
    monkeypatch, separate, expected_calls
):
    v, _, _, m, a = position18()
    g = Guard(v, Evidence(v.history))
    calls = []
    base = fake(m)

    def run(job, *, policy):
        calls.append(job)
        return policy(base).choose(v, g, m, (a,))

    monkeypatch.setattr(chase_trial.games.ev.web, "player", base, raising=False)
    monkeypatch.setattr(chase_trial.trial, "run", run)
    monkeypatch.setattr(intent, "votes", lambda *_: 3)
    monkeypatch.setattr(intent, "agreements", lambda *a, **kw: 2)
    r = chase_trial.run("job", separate=separate)
    assert r == {
        "one": a,
        "half": None,
        "direct": None,
        "hold": None,
        "majority": a,
        "adaptive": a,
    }
    assert len(calls) == expected_calls


def test_observed_contact_does_not_count_as_predicted_quiet_chase():
    v, _, _, _, a = position("163b-1")
    b = army(v, 1)
    assert intent.reply(base_for(lambda *_: ((29, 19), None)), v, b, a) is None


def test_actual_chase_label_follows_the_original_piece(monkeypatch):
    events = [[0, 1, 2, 0], [1, 45, 40, 0], [0, 7, 8, 0], [1, 45, 30, 0]]
    monkeypatch.setattr(
        chase_forecast, "scan", lambda *a, **kw: [(0, {"forcing": {(45, 30)}})]
    )
    monkeypatch.setattr(chase_forecast, "audit", lambda *a: [(2, 0, set(), True)])
    (r,) = chase_forecast.grade(([0] * 60, 0, events), None, None)
    assert r["taken_next"] and not r["played"] and not r["delayed"]


def test_posterior_repeats_are_not_extra_games(monkeypatch):
    from scripts import chase_sensitivity as sensitivity

    v, _, _, m, _ = position18()

    def count(base, v, m, forcing, *, seed):
        assert forcing == {(51, 50), (51, 46)}
        return int(seed % 2 == 0)

    def fit(base, v, *, stop, seed, quorum):
        return 0 if seed % 4 == 1 else stop

    monkeypatch.setattr(intent, "votes", count)
    monkeypatch.setattr(intent, "agreements", fit)
    assert sensitivity.vary(None, v, m) == {
        "trials": 16,
        "support": 8,
        "positive": 8,
        "half": 0,
        "fallback": 4,
        "unsupported": 4,
    }


def test_no_future_reply_leaks_into_proposal_scan(monkeypatch):
    v, first, h, m, _ = position18()
    from junqi.search.sampling import opening

    seen = []

    def predict(base, nets, u, move, *, fit):
        if len(u.history) == len(h):
            assert u == v and move == m
            seen.append((u, move))
            return {"optional": True}
        return {}

    monkeypatch.setattr(chase_forecast, "predict", predict)
    for reply in ((51, 46), (51, 50)):
        transcript = h + [[0, *m, 0, -1, -1], [1, *reply, 0, -1, -1]]
        assert list(chase_forecast.scan(None, None, opening(v), first, transcript)) == [
            (len(h), {"optional": True})
        ]
    assert seen == [(v, m)] * 2


@pytest.mark.parametrize("votes,matched", [(0, 0), (1, 0), (2, 8), (3, 8)])
def test_require_separate_worlds_to_match_each_move(monkeypatch, votes, matched):
    v, f, h, _, _ = position18()
    samples = [army(v, i) for i in range(3)]
    own = [private_setup(b, 1) for b in samples]
    assert len(set(map(tuple, own))) == 3
    monkeypatch.setattr(intent.paired_reserve, "sample", lambda *a, **kw: samples)

    def act(hand, seat, first, prefix):
        assert seat == 1 and first == f
        m = tuple(h[len(prefix)][1:3])
        if own.index(hand) < votes:
            return m, None
        u = reconstruct(hand, seat, f, prefix)
        return next(rotate(a, 1) for a in u.actions if rotate(a, 1) != m), None

    assert intent.agreements(base_for(act), v, quorum=2) == matched
    assert intent.agreements(base_for(act), v, quorum=1) == (8 if votes else 0)


@pytest.mark.parametrize("q", [0, 4])
def test_invalid_agreement_threshold(q):
    v, *_ = position18()
    with pytest.raises(ValueError, match="invalid quorum"):
        intent.agreements(None, v, quorum=q)


@pytest.mark.parametrize("t,target", [(4, (39, 24)), (6, (44, 19))])
def test_replay_can_defer_a_bomb_with_the_same_public_prefix(monkeypatch, t, target):
    from scripts import chase_replay

    row = json.loads(Path(__file__).with_name("chase_bombs.json").read_text())
    own, h = [0] * 30 + row["own"], row["h"]
    old = tuple(h[t][1:3]) if t < len(h) else tuple(row["old"])
    v = reconstruct(own, 0, 0, h[:t])
    assert v.board[old[0]] == 10
    monkeypatch.setattr(
        chase_replay,
        "neural_prior",
        lambda actor, w: [float(a == target) for a in w.actions],
    )
    for k in (0, 3):
        for args in unchanged(v, army(v, k), 0, h[:t]):
            w = reconstruct(*args)
            assert chase_replay.alternate(None, w, old) == target
    with pytest.raises(ValueError, match="bomb"):
        chase_replay.alternate(None, v, target)


def test_cannot_drop_a_bomb_counterfactual(tmp_path):
    from scripts import chase_replay

    f = tmp_path / "pairs"
    f.write_text("")
    with pytest.raises(ValueError):
        chase_replay.report(f)


def test_every_short_flag_block_in_game_72_still_concedes_an_officer():
    from junqi.search.clean_capture import conceded
    from junqi.search.rescue import Defence
    from scripts.chase_exits import blocks

    row = json.loads(Path(__file__).with_name("chase_flag.json").read_text())
    v = reconstruct(*cost_stress.inputs(row))
    proof = Defence(v)
    assert proof.guard.known[50] == {9}
    assert not proof.check(v.actions, 2, True)
    options = blocks(v, tuple(row["old"]))
    assert set(options) == {(46, 51), (46, 52), (53, 51), (53, 52)}
    for a in options:
        assert conceded(proof.guard, a) == {(50, a[1])}
        assert not blocks(v, a)
