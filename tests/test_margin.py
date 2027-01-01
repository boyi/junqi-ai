"""Masked rescue proposals, coupled world scoring and intervention policy."""

import json
from dataclasses import replace
from pathlib import Path
from random import Random
from types import SimpleNamespace

import pytest
import torch

from junqi.challenge119 import reverse
from junqi.envs.game import reconstruct, rotate
from junqi.models import margin as model
from junqi.search import advance140, margin, matched, paired_reserve
from junqi.search.evidence import ORIGINS, Evidence
from junqi.search.guard import Guard
from junqi.search.sampling import Sampler, opening
from scripts import margin_fit as fit
from scripts import margin_gamescore as trial
from scripts import margin_rows
from scripts import margin_scan as scan
from scripts.branch_audit import unchanged


def case():
    c = json.loads(Path(__file__).with_name("margin_view.json").read_text())
    own = [0] * 30 + c["own"]
    args = own, 0, c["first"], c["prefix"]
    return args, reconstruct(*args), margin.Offer(tuple(c["old"]), tuple(c["new"]))


def actor(v, q, monkeypatch):
    def prior(a, u):
        return [float(m == q.new) for m in u.actions]

    monkeypatch.setattr(margin, "neural_prior", prior)
    return SimpleNamespace(
        search=SimpleNamespace(distribution=lambda *_: torch.ones((25, 12)))
    )


def test_confirmed_commander_is_not_forgotten_after_the_bomb_advances(monkeypatch):
    args, v, q = case()
    bot = actor(v, q, monkeypatch)
    g = Guard(v, Evidence(v.history))
    assert g.known[48] == {9} and v.board[47] == 7
    assert margin.exposed(g, {48: {9: 1}}, q.old) == 7
    assert margin.exposed(g, {48: {9: 1}}, q.new) == 0
    assert margin.propose(bot, v, q.old) == q
    own, _, f, h = args
    a = scan.first_offer(bot, own, f, h + [[0, *q.old, 0, -1, -1]])
    assert margin_rows.unpack({"offer": json.loads(json.dumps(a))}) == (v, q)
    assert a["new"] == list(q.new) and a["old"] == list(q.old)
    assert a["prefix"] == h


def test_recapture_and_engineer_only_detour_do_not_create_false_rescues(monkeypatch):
    g = SimpleNamespace(possible=[0] * 60)
    g.possible[47] = 7
    g.possible[48] = -1
    g.possible[30] = 2
    g.possible[52] = 10
    rows = {48: {1: 0.2, 8: 0.8}}
    monkeypatch.setattr(
        margin, "moves", lambda b, side: [(48, 47)] if side else [(52, 47)]
    )
    assert not margin.exposed(g, rows, (30, 31))
    g.possible[52] = 6
    assert margin.exposed(g, rows, (30, 31)) == pytest.approx(5.6)
    monkeypatch.setattr(margin, "turns", lambda *a: True)
    assert not margin.exposed(g, rows, (30, 31))


def test_cannot_read_hidden_ranks_or_use_illegal_moves():
    _, v, q = case()
    b = list(v.board)
    b[48] = -9
    with pytest.raises(ValueError, match="unmasked"):
        margin.propose(None, replace(v, board=tuple(b)), q.old)
    with pytest.raises(ValueError, match="illegal"):
        margin.propose(None, v, (47, 47))
    with pytest.raises(ValueError, match="unmasked"):
        margin.sample(None, replace(v, board=tuple(b)), q, 15902)


@pytest.mark.parametrize(
    "pending,post,delta,changed",
    [
        (False, False, 0.05, False),
        (False, False, 0.051, True),
        (True, False, 0.2, False),
        (False, True, 0.2, False),
    ],
)
def test_each_offer_consumes_its_turn_and_never_overrides_a_plan(
    monkeypatch, pending, post, delta, changed
):
    args, _, q = case()
    own, _, f, h = args
    initial = margin.State(advance140.State(warned=pending))
    after = advance140.State(early=post)
    base = SimpleNamespace(
        actor=None, step=lambda _, seat, *a: (rotate(q.old, seat), after)
    )
    calls = []

    def proposal(*a):
        calls.append(a[-1])
        return q

    monkeypatch.setattr(margin, "propose", proposal)
    monkeypatch.setattr(margin, "judge", lambda *a: {"paired": delta})
    agent = margin.Player(base, None)
    for seat in (0, 1):
        p = own[::-1] if seat else own
        prefix = list(map(reverse, h)) if seat else h
        a = (p, seat, f ^ seat, prefix)
        m, z = agent.step(*a, initial)
        assert m == rotate(q.new if changed else q.old, seat)
        assert z == margin.State(after, True)
        assert agent.step(*a, z) == (rotate(q.old, seat), z)
    assert calls == [q.old, q.old]


def test_trained_judge_is_antisymmetric_and_held_positions_cannot_enter_fit():
    rng = Random(159)
    x = [[rng.random() for _ in range(model.WIDTH)] for _ in range(2)]
    row = {"group": "142", "x": x, "labels": [1, 0] * 12}
    with torch.random.fork_rng():
        judge = fit.train([row])
        encoded = {k: v.tolist() for k, v in judge.state_dict().items()}
        other = model.load(encoded)
    y = judge.predict(x)
    assert other.predict(x) == y
    assert other.predict(x[::-1]) == pytest.approx(
        {k: -v for k, v in y.items()}, abs=1e-6
    )
    assert other.predict([x[0]] * 2) == pytest.approx(
        dict.fromkeys(model.MODES, 0), abs=1e-6
    )
    encoded["coeff"][2][-1] = 0.5
    with pytest.raises(ValueError, match="coefficients"):
        model.load(encoded)
    for tag in (*fit.data.VALID, *fit.data.TEST, *fit.schedule.TEST):
        with pytest.raises(ValueError, match="training"):
            fit.train([{"group": tag}])
    with pytest.raises(ValueError, match="labels"):
        fit.difference([0, 1])
    assert margin.INPUT_SEED != margin.LABEL_SEED


def test_second_physical_referee_and_hidden_replacements(monkeypatch):
    args, v, q = case()
    own, _, f, h = args
    bot = actor(v, q, monkeypatch)
    sampler = Sampler(Evidence(v.history), [[1.0] * 12 for _ in ORIGINS])
    rng = Random(15999)
    worlds = []
    for _ in range(margin.DRAWS):
        b = opening(v)
        for k, r in sampler.draw(rng).items():
            b[k] = -r
        worlds.append(b)
        for raw in unchanged(v, b, f, h):
            assert margin.propose(bot, reconstruct(*raw), q.old) == q
    assert len(set(map(tuple, worlds))) > 1
    monkeypatch.setattr(paired_reserve, "sample", lambda *a, **kw: worlds)

    def choose(s):
        u = s.decision()
        assert all(t >= 0 or t in (-12, -13) for t in u.board)
        return u.actions[0]

    def finish(actor, sims):
        for s in sims:
            while not s.game.is_terminal():
                s.move(choose(s))
        return [(1 + s.game.get_rewards()[0]) / 2 for s in sims]

    def other(actor, arms):
        for s in arms:
            while s.live():
                s.step(choose(s))

    monkeypatch.setattr(matched, "finish", finish)
    monkeypatch.setattr(margin_rows.entry_pairs, "finish", other)
    base = SimpleNamespace(actor=bot, base=SimpleNamespace(nets=None))
    b, sims, scores = margin.sample(base, v, q, margin.INPUT_SEED)
    margin_rows.mirror(bot, b, q, f, h, sims, scores)
    x = margin.inputs(base, v, q, sims, scores)
    assert all(len(a) == model.WIDTH for a in x)
    assert [a[-3] for a in x] == [sum(scores[i::2]) / len(b) for i in (0, 1)]
    assert v == reconstruct(own, 0, f, h)
    scores[0] = (scores[0] + 0.5) % 1.5
    with pytest.raises(ValueError, match="seat"):
        margin_rows.mirror(bot, b, q, f, h, sims, scores)


def test_realized_loss_is_distinct_from_a_trade():
    _, v, q = case()
    start = [[0, *q.old, 0, -1, -1], [1, 48, 47, 1, -1, -1]]
    assert trial.lost(v, start)
    assert not trial.lost(v, start + [[0, 42, 47, 3, -1, -1]])
    assert not trial.lost(v, [[0, *q.new, 0, -1, -1], [1, 48, 47, 0, -1, -1]])


def test_certain_capture_is_checked_before_and_after_rescue():
    from scripts.margin_audit import certain

    _, v, q = case()
    assert certain(v, q.old)
    assert not certain(v, q.new)


def test_simulated_information_counts_only_our_material_and_public_outcomes():
    events = [
        (0, 30, 20, 0, 10, -1, -1),
        (1, 48, 47, 1, 7, -1, -1),
        (0, 38, 33, 3, 9, 56, -1),
        (1, 29, 34, 2, 4, -1, -1),
    ]
    sim = SimpleNamespace(
        history=[(0, 30, 25, 2, 7, -1, -1)] + events, prefix=tuple(range(len(events)))
    )
    row = margin.contacts(sim, 0.5)
    assert row[:3] == (7, 16, 16)
    assert row[3:6] == (0, 2, 2)
    assert row[6:9] == (1, 2, 2)
    assert row[9:12] == (0, 0, 0)
    assert row[-3:] == (0.5, 0, 0)


def test_probe_only_counts_the_action_selected_by_the_frozen_judge(monkeypatch):
    from scripts.margin_probe import observe

    args, _, q = case()
    own, _, f, h = args
    monkeypatch.setattr(
        margin, "propose", lambda a, v, m: q if len(v.history) == len(h) else None
    )
    monkeypatch.setattr(margin, "judge", lambda *args: {"paired": 0.05})
    result = observe(
        SimpleNamespace(actor=None),
        None,
        own,
        f,
        h + [[0, *q.old, 0, -1, -1], [1, 48, 47, 1, -1, -1]],
    )
    assert result["offers"] == result["first_lost"] == result["covered_loss"] == 1
    assert result["chosen"] == result["chosen_lost"] == 0


def test_whole_board_mode_includes_unmoved_and_distant_threats(monkeypatch):
    _args, v, q = case()
    bot = actor(v, q, monkeypatch)
    e = Evidence(v.history)
    g = Guard(v, e)
    current = margin.forecast(bot, v, e, g)
    full = margin.forecast(bot, v, e, g, whole=True)
    assert set(current) < set(full) == set(g.known)
    assert all(current[i] == full[i] for i in current)
    assert any(not v.moved[i] for i in full)
    assert margin.exposed(g, current, q.old, only=47) == 7
    assert margin.exposed(g, current, q.old, only=20) == 0
    assert not margin.eligible(replace(v, history=()), q.old, whole=True)


def test_retrospective_tracking_keeps_the_officer_under_replay(monkeypatch):
    from scripts.margin_probe import before_capture

    args, v, q = case()
    own, _, first, h = args
    tags = before_capture(actor(v, q, monkeypatch), own, first, h, v, q.old, 47, 48)
    assert {"current_risk", "current_clear", "current_screened"} <= tags


def test_saving_the_brigade_for_only_one_turn_still_counts_as_a_loss():
    from scripts.margin_follow import two_turns

    s = json.loads(Path(__file__).with_name("margin_chase.json").read_text())
    s["own"] = [0] * 30 + s["own"]
    v, q = margin_rows.unpack({"offer": s})
    h = s["line"]
    assert list(q.new) == h[0][1:3] == [52, 53] and v.board[52] == 6
    assert not trial.lost(v, h)
    assert not two_turns(s, h[:3])
    assert two_turns(s, h)


def test_unconditional_rescue_has_only_match_local_state(monkeypatch):
    args, v, q = case()
    bot = actor(v, q, monkeypatch)
    base = SimpleNamespace(
        actor=bot, step=lambda own, seat, *a: (rotate(q.old, seat), advance140.State())
    )
    player = margin.RescuePlayer(base)
    move, pending = player.step(*args)
    assert move == q.new
    assert player.step(*args, pending) == (q.old, pending)
    assert player.step(*args) == (q.new, pending)
    trace = trial.Alternative(base)
    assert trace.step(*args) == (q.new, pending)
    assert trace.offer == (len(v.history), q)


def test_bomb_can_protect_the_brigade_from_a_known_commander_without_charging_it():
    from junqi.search.guard import after
    from scripts.margin_audit import certain

    s = json.loads(Path(__file__).with_name("margin_bomb.json").read_text())
    s["own"] = [0] * 30 + s["own"]
    v, q = margin_rows.unpack({"offer": s})
    g = Guard(v, Evidence(v.history))
    assert g.known[46] == {9} and v.board[45] == 6
    assert v.board[36] == 10 and q.new == (36, 35)
    assert certain(v, q.old) and not certain(v, q.new)
    for m, expected in ((q.old, False), (q.new, True)):
        b = after(g.possible, *m)
        assert (46, 45) in margin.moves(b, 1)
        reply = after(b, 46, 45)
        assert ((35, 45) in margin.moves(reply, 0)) == expected
