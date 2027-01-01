"""Masking, side parity and exchange accounting, without weights or human games."""

import json
from dataclasses import replace
from pathlib import Path
from random import Random
from types import SimpleNamespace

import pytest
import torch
from junqi._engine import Game

from junqi.envs.game import reconstruct, rotate
from junqi.models import ledger as model
from junqi.search import advance140, ledger, margin
from junqi.search.evidence import ORIGINS, Evidence
from junqi.search.sampling import Sampler, opening
from scripts import ledger_eval, ledger_probe, ledger_train
from scripts.branch_audit import unchanged


def case(n=33):
    s = json.loads(Path(__file__).with_name("aftermath_gaps.json").read_text())[str(n)]
    s["own"] = [0] * 30 + s["own"]
    v = reconstruct(s["own"], 0, s["first"], s["prefix"])
    q = margin.Offer(*(tuple(s[k][0][1:3]) for k in ("old", "new")))
    return s, v, q


def worlds(v):
    rng = Random(162)
    sampler = Sampler(Evidence(v.history), [[1.0] * 12 for _ in ORIGINS])
    for _ in range(3):
        b = opening(v)
        for i, r in sampler.draw(rng).items():
            b[i] = -r
        yield b


@pytest.mark.parametrize("n", [33, 91])
def test_pair_estimates_depend_on_private_input_not_actual_enemy(n, monkeypatch):
    s, v, q = case(n)
    draws = list(worlds(v))
    assert draws[0] != draws[1]
    monkeypatch.setattr(ledger, "COUNT", 2)

    def sample(actor, nets, x, *, count, seed):
        assert x == v and count == 2
        return draws[:2]

    monkeypatch.setattr(ledger.paired_reserve, "sample", sample)
    monkeypatch.setattr(margin, "propose", lambda actor, x, m: q)

    # Force the same simple local policy on both independent referees.
    def choices(actor, views):
        for x in views:
            ledger.check(x)
        return [x.actions[0] for x in views]

    monkeypatch.setattr(ledger, "choices", choices)
    base = SimpleNamespace(
        actor=None,
        base=SimpleNamespace(nets=[]),
        step=lambda own, seat, *args: (rotate(q.old, seat), advance140.State()),
    )
    nets = [model.Net().eval()]
    with torch.no_grad():
        stats = ledger_eval.audit(base, nets, v, q, s)
    for args in unchanged(v, draws[2], s["first"], s["prefix"]):
        obs = reconstruct(*args)
        _, sims, scores = ledger.simulate(base, nets, obs, q)
        assert ledger.reduce_pairs(scores) == stats["delta"]
        assert [sim.prefix[0][1:3] for sim in sims] == [q.old, q.new] * 2
        assert all(len(sim.prefix) == 13 or sim.game.is_terminal() for sim in sims)
        assert ledger.Player(base, nets).step(*args)[1].used


@pytest.mark.parametrize("n", [33, 91])
def test_opponent_mask_rejected_before_world_sampling(n):
    _s, v, q = case(n)
    b = list(v.board)
    b[b.index(-13)] = -7
    with pytest.raises(ValueError, match="unmasked"):
        ledger.simulate(None, [], replace(v, board=tuple(b)), q)
    with pytest.raises(ValueError, match="masked"):
        model.army(b, 0, True)
    with pytest.raises(ValueError, match="invalid|expected"):
        ledger.simulate(None, [], v, margin.Offer(q.old, (1, 3)))


@pytest.mark.parametrize("n,new", [(33, [0, 1, 0, 0]), (91, [1, 0, 1, 1])])
def test_trades_and_failed_attacks_are_never_free(n, new):
    s, _, _ = case(n)
    assert ledger_probe.labels(s, s["old"]).tolist() == [1, 0, 0, 0]
    assert ledger_probe.labels(s, s["new"]).tolist() == new


def test_marshal_trade_charged_to_both_armies_and_one_way_attacks_only_once():
    b = [0] * 60
    b[30], b[25], b[31], b[26] = 9, -9, 5, -6
    # Postgame labels only. The opponent then attacks the colonel.
    h = [[0, 30, 25, 3, 56, 3], [1, 26, 31, 1, -1, -1]]
    assert ledger_eval.exchange(b, 0, [], h) == [(1, 0, 1, 1), (0, 0, 1, 1)]
    h = [[0, 31, 26, 2, -1, -1], [1, 25, 30, 3, 56, 3]]
    assert ledger_eval.exchange(b, 0, [], h) == [(0, 1, 1, 1), (0, 0, 1, 1)]


@pytest.mark.parametrize("n", [33, 91])
def test_swapping_real_seats_preserves_resource_inputs_and_value(n):
    s, v, _ = case(n)
    b = next(worlds(v))
    a = Game(b, s["first"])
    other = Game([-r for r in b[::-1]], s["first"] ^ 1)
    for e in s["prefix"]:
        a.step(tuple(e[1:3]))
        other.step(rotate(e[1:3], 1))
    x = model.position(a, 0)
    assert x == model.position(other, 1)
    assert model.position(a, 1) == x[::-1]
    assert len(x[0]) == model.WIDTH
    assert x[0] == model.army(v.board, v.quiet, True)
    nets = [model.Net().eval()]
    p = model.estimate(nets, [x, x[::-1]])
    assert torch.allclose(p[0] + p[1], torch.ones(2), atol=1e-6)


def test_stock_cannot_infer_geometric_changes_from_opponent_or_turn():
    x = torch.randn(8, 2, model.WIDTH)
    y = x.clone()
    y[:, :, model.STOCK :] = 0
    m = model.Net()
    assert torch.equal(m(x)[:, 0], m(y)[:, 0])
    assert torch.equal(m(x), -m(x.flip(1)))
    with pytest.raises(ValueError, match="frozen"):
        model.estimate([m], [])


def test_training_rows_replay_both_seats_and_reject_wrong_scores():
    s, v, _ = case()
    b = next(worlds(v))
    a = Game(b, s["first"])
    h = list(s["prefix"])
    for e in h:
        a.step(tuple(e[1:3]))
    while not a.is_terminal():
        h.append(a.step(tuple(a.get_legal_actions()[0])))
    y = (1 + a.get_rewards()[0]) / 2
    g = {"board": b, "first": s["first"], "events": h, "score": y}
    assert len(ledger_train.rows(g)) == len(h)
    assert ledger.leaves([], [a], 0) == ((y, y),)
    assert ledger.leaves([], [a], 1) == ((1 - y, 1 - y),)
    with pytest.raises(ValueError, match="bad result"):
        ledger_train.rows(dict(g, score=(y + 0.5) % 1))


def test_equal_game_weight_and_no_terminal_features_in_supervision(tmp_path):
    torch.save(
        {"x": torch.zeros(4, 2, model.WIDTH), "lengths": [1, 3], "scores": [0.0, 1.0]},
        tmp_path / "fit.pt",
    )
    _, y, w = ledger_train.dataset(tmp_path, "fit")
    assert y.tolist() == [0, 1, 1, 1]
    assert w[0] == w[1:].sum()


def test_pair_order_reverses_deltas_and_veto_has_explicit_tolerance():
    batch = [(0.0, 0.2), (1.0, 0.19)] * ledger.COUNT
    x = ledger.reduce_pairs([batch] * len(ledger.DEPTHS))
    y = ledger.reduce_pairs([batch[::-1]] * len(ledger.DEPTHS))
    assert all(a == -b and c == -d for (a, c), (b, d) in zip(x, y, strict=True))
    vote = ledger.votes(x)
    assert vote["stock"] and vote["veto"] and not vote["combined"]
    with pytest.raises(ValueError, match="incomplete"):
        ledger.reduce_pairs([batch[:-1]] * len(ledger.DEPTHS))


@pytest.mark.parametrize("before,after", [(True, False), (False, True), (True, True)])
def test_no_override_when_an_existing_plan_is_in_flight(monkeypatch, before, after):
    s, _v, q = case()
    monkeypatch.setattr(margin, "propose", lambda *args: q)
    prior = margin.State(advance140.State(early=before))
    post = advance140.State(warned=after)
    base = SimpleNamespace(actor=None, step=lambda *a: (q.old, post))
    bot = ledger.Player(base, None)
    assert bot.step(s["own"], 0, s["first"], s["prefix"], prior) == (
        q.old,
        margin.State(post, True),
    )


@pytest.mark.parametrize(
    "rank,ranks,expected",
    [
        (7, [8, 9, 10, 7], 0.5),
        (9, [8, 9], 0.0),
        (9, [11], 1.0),
        (6, [6, 10], 0.0),
        (8, [9, 10], 0.5),
    ],
)
def test_only_unilateral_defeat_counts_as_a_crash(rank, ranks, expected):
    from junqi.search.reconsider import crash_risk

    assert crash_risk(rank, ranks, [1.0] * 12) == expected
    assert crash_risk(rank, ranks, [0.0] * 12) == expected


def test_probability_renormalizes_after_public_elimination():
    from junqi.search.reconsider import crash_risk

    # The impossible identities carry most of the mass.
    row = [1.0] * 12
    row[7] = 0.02
    row[8] = 0.03
    assert crash_risk(8, {8, 9}, row) == pytest.approx(0.6)


@pytest.mark.parametrize("n", [33, 91])
def test_retreat_rechecked_after_public_reply_in_both_seats(n, monkeypatch):
    from junqi.search import reconsider
    from scripts.ledger_stress import case as position

    v, m, first, h = position(n)
    bot = SimpleNamespace(
        search=SimpleNamespace(distribution=lambda *args: torch.ones(25, 12) / 12)
    )
    prob = torch.zeros(25, 12)
    prob[:, 7] = 0.65
    prob[:, 6] = 0.35
    monkeypatch.setattr(reconsider, "posterior", lambda *args: prob)
    monkeypatch.setattr(
        reconsider,
        "neural_prior",
        lambda actor, u: [float(m == (34, 39)) for m in u.actions],
    )
    base = SimpleNamespace(
        actor=bot, step=lambda own, seat, *args: (rotate(m, seat), advance140.State())
    )
    player = reconsider.Player(base)
    expected = (34, 39) if n == 33 else m
    for b in worlds(v):
        for args in unchanged(v, b, first, h):
            raw, z = player.step(*args)
            assert rotate(raw, args[1]) == expected
            assert z.used == (n == 33)
            already = margin.State(advance140.State(), True)
            assert player.step(*args, already) == (rotate(m, args[1]), already)
            pending = margin.State(advance140.State(early=True))
            assert player.step(*args, pending)[0] == rotate(m, args[1])


def test_diagnostic_uses_same_zero_and_tiny_mass_rules(monkeypatch):
    from scripts import ledger_contacts as audit
    from scripts.ledger_stress import case as position

    v, m, *_ = position(33)
    search = SimpleNamespace(distribution=lambda *a: torch.zeros(25, 12))
    base = SimpleNamespace(
        actor=SimpleNamespace(search=search), base=SimpleNamespace(nets=None)
    )
    tiny = torch.zeros(25, 12)
    tiny[:, 7] = 1e-19
    monkeypatch.setattr(audit, "posterior", lambda *a: tiny)
    b = next(worlds(v))
    monkeypatch.setattr(
        audit.paired_reserve, "sample", lambda *a, count, **k: [b] * count
    )
    _, ps = audit.risks(base, v, m)
    assert ps[1] == ps[0] > 0
    assert ps[2] == 1.0


def test_diagnostic_ordering_counts_ties_and_requires_two_classes():
    from scripts.ledger_contacts import ordering

    assert ordering([[1, 0.1, 0.9, 0.5]]) is None
    assert ordering([[1, 0.1, 0.9, 0.5], [0, 0.4, 0.2, 0.5]]) == [0.0, 1.0, 0.5]


@pytest.mark.parametrize("n", [33, 91])
def test_student_inputs_stop_strictly_before_the_training_action(n):
    from scripts.ledger_distill import decisions

    s, v, q = case(n)
    b = next(worlds(v))

    def example(m):
        g = {
            "board": b,
            "first": s["first"],
            "events": s["prefix"] + [[0, *m, 0, -1, -1]],
        }
        return list(decisions(g))[-1]

    assert example(q.old) == (v, v.actions.index(q.old))
    assert example(q.new) == (v, v.actions.index(q.new))


def test_student_is_used_only_for_lookahead(monkeypatch):
    s, v, q = case()
    actor = object()
    student = object()
    base = SimpleNamespace(actor=actor, step=lambda *a: (q.old, advance140.State()))
    ledger_player = ledger.Player(base, [], student)
    monkeypatch.setattr(margin, "propose", lambda a, *args: q if a is actor else None)

    def estimate(b, nets, x, offer, *, policy):
        assert b is base and policy is student and x == v and offer == q
        return (
            None,
            None,
            [[(0.0, 0.0), (0.0, 1.0)] * ledger.COUNT for _ in ledger.DEPTHS],
        )

    monkeypatch.setattr(ledger, "simulate", estimate)
    raw, z = ledger_player.step(s["own"], 0, s["first"], s["prefix"])
    assert z.used and raw == q.new and ledger_player.actor is actor


@pytest.mark.parametrize("n,near,short", [(14, True, 0.044), (21, False, -0.070)])
def test_protect_a_flag_race_or_a_losing_reply_cycle(n, near, short):
    from junqi.search import reconsider

    record = json.loads(Path(__file__).with_name("ledger_gaps.json").read_text())[
        str(n)
    ]
    q = margin.Offer(tuple(record["old"]), tuple(record["new"]))
    v = reconstruct([0] * 30 + record["own"], 0, record["first"], record["prefix"])
    assert q.old in v.actions and q.new in v.actions
    assert reconsider.advance(v, q.old) is near
    delta = [(0.0, short if d == 3 else 0.1) for d in ledger.DEPTHS]
    assert ledger.votes(delta)["combined"]
    assert not reconsider.protect(v, q, delta)


def test_division_retreat_survives_a_small_short_term_cost():
    from junqi.search import reconsider
    from scripts.ledger_stress import case as position

    v, m, _, _ = position(33)
    q = margin.Offer(m, (34, 39))
    assert reconsider.protect(v, q, [(0.0, -0.037)] * len(ledger.DEPTHS))
