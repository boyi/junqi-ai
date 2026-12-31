"""Cross-check the sampled two-step solver with the actual referee, in both seats."""

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from junqi._engine import Game, public_coverage

from junqi.challenge119 import reverse
from junqi.envs.game import reconstruct, rotate
from junqi.search import escape_plan as ep
from junqi.search.tree import Simulation
from scripts.escape_study import lesson, scenario


def exhaustive(board, row, action, seat):
    full = [
        x if x >= 0 else 1 - m.bit_length() for x, m in zip(board, row, strict=True)
    ]
    if seat:
        full = [-x for x in full[::-1]]

    def move(game, m):
        e = game.step(m)
        return reverse(e) if seat else tuple(e)

    def copy(g):
        b, side, quiet = g.get_global_state()
        assert quiet < 4
        # No quiet deadline in this synthetic position.
        return Game.position(b, side)

    def loses(g):
        return g.is_terminal() and g.get_rewards()[seat] < 0

    away = Game.position(full, seat)
    x = move(away, rotate(action, seat))
    sets = {}
    for attack in away.get_legal_actions():
        home = copy(away)
        y = move(home, attack)
        if loses(home):
            return None
        if home.is_terminal():
            continue
        safe = set()
        for response in home.get_legal_actions():
            threat = copy(home)
            move(threat, response)
            for attack2 in threat.get_legal_actions():
                end = copy(threat)
                move(end, attack2)
                if loses(end):
                    break
            else:
                safe.add(rotate(response, seat))
        sets[(x, y)] = safe
    return sets


def test_individual_defences_are_incompatible_after_the_same_observation():
    b, rows, act = scenario()
    first, upper, best, branches = public_coverage(b, rows, 0, [act])[0]
    assert first == upper == 7 and best.bit_count() == 2
    ref = [exhaustive(b, row, act, 0) for row in rows]
    assert ref == [exhaustive(b, row, act, 1) for row in rows]
    event = ((0, 47, 48, 0, -1, -1), (1, 41, 42, 0, -1, -1))
    assert all(all(q.values()) for q in ref)
    assert ref[0][event].isdisjoint(ref[2][event])
    chosen = [q for i, q in enumerate(ref) if best & (1 << i)]
    expected = {
        k: set.intersection(*(q[k] for q in chosen if k in q))
        for k in set.union(*(set(q) for q in chosen))
    }
    assert all(expected.values())
    assert {(tuple(x), tuple(y)): set(ms) for x, y, ms in branches} == expected
    assert public_coverage(b, rows[:1] + rows[2:], 0, [act])[0][2].bit_count() == 1


def test_bad_samples_and_early_draw():
    b, rows, act = scenario()
    for invalid in [[], rows * 6, [[0] * 60]]:
        with pytest.raises(ValueError):
            public_coverage(b, invalid, 0, [act])
    assert public_coverage(b, rows, 69, [act]) == [(7, 7, 7, [])]
    rows[0][17] |= 1 << 6
    with pytest.raises(ValueError):
        public_coverage(b, rows, 0, [act])
    b[17] = -3
    with pytest.raises(ValueError):
        public_coverage(b, rows[1:], 0, [act])


def test_guarding_the_last_piece_must_not_concede_the_flag():
    # 137 game 55. Only a single active officer on our side. A possible
    # engineer can hit the officer; the known engineer at K3 can take our flag.
    b = [0] * 60
    for i, x in {50: 5, 55: 11, 56: 12, 57: 11, 58: 3}.items():
        b[i] = x
    row = [0] * 60
    for i, r in {1: 12, 52: 1, 5: 1}.items():
        b[i] = -13
        row[i] = 1 << r
    first, upper, best, _ = public_coverage(b, [row], 4, [(50, 46)])[0]
    assert first == 1 and upper == best == 0
    assert public_coverage(b, [row], 4, [(50, 52)])[0][2] == 1


def route(first, upper, best, n=2):
    return ep.Route((1, 2), first, upper, best, {(): tuple(range(n))})


def test_never_swap_covered_armies_for_other_draws():
    old = route(0xFF, 15, 7)
    assert ep.improvement(old, route(0xFF, 0xFF, 0xFF), False) == "coverage"
    assert ep.improvement(old, route(0xFFF, 0xFFF, 0xFF7), True) is None
    assert ep.improvement(old, route(0xF7F, 0xF7F, 0xF7F), True) is None
    full = 2**16 - 1
    forced = route(full, full, full, 1)
    wide = route(full, full, full)
    assert ep.improvement(forced, wide, True) == "exits"
    assert ep.improvement(forced, wide, False) is None


def test_hidden_replacements_reproduce_plans_and_answers(monkeypatch):
    row = json.loads(Path(__file__).with_name("last_mobile.json").read_text())
    own = [0] * 30 + row["own"]
    first = row["first"]
    events = row["events"]
    v = reconstruct(own, 0, first, events[:100])
    back = reconstruct(own[::-1], 1, first ^ 1, list(map(reverse, events[:100])))
    assert v == back
    actor = SimpleNamespace(
        search=SimpleNamespace(distribution=lambda ev, h: torch.ones(25, 12) / 12)
    )
    monkeypatch.setattr(ep, "neural_prior", lambda actor, v: [1.0] * len(v.actions))
    masks = ep.worlds(actor, v)
    assert masks == ep.worlds(actor, back)
    assert len(set(map(tuple, masks))) > 1
    # Use a reproducible alternative pair of compatible armies as ground truth.
    ev = ep.Evidence(v.history, stable_sampling=True)
    for b in list(ep.draw(v, ev, [[1 / 12] * 12] * 25, 139))[:2]:
        u = Simulation(b, v.history).decision()
        assert ep.worlds(actor, u) == masks
    leak = replace(v, board=(-1, *v.board[1:]))
    with pytest.raises(ValueError, match="unmasked"):
        ep.worlds(actor, leak)
    with pytest.raises(ValueError, match="unmasked"):
        ep.propose(actor, leak, (15, 10))
    with pytest.raises(ValueError, match="illegal"):
        ep.propose(actor, v, (18, 18))
    assert ep.propose(actor, v, (15, 10)) == ep.propose(actor, back, (15, 10))

    # Construct a follow-up on the observed line, then remove its witness.
    u = reconstruct(own, 0, first, events[:102])
    old = tuple(events[102][1:3])
    m = next(a for a in u.actions if a != old)
    obs = tuple(map(tuple, events[100:102]))
    nxt = ep.Route(tuple(events[100][1:3]), 1, 1, 1, {obs: (m,)})
    p = ep.Plan(v, nxt, nxt, "coverage")
    assert ep.follow(actor, u, old, p) == m
    assert ep.follow(actor, u, m, p) == m
    assert ep.follow(actor, u, old, replace(p, new=replace(nxt, replies={}))) == old
    with pytest.raises(ValueError, match="unexpected"):
        ep.follow(actor, v, nxt.move, p)


def test_lesson_only_publishes_the_mask_and_reply_sets():
    b, rows, act = scenario()
    demo = lesson()
    assert set(demo) == {"board", "answers"}
    assert min(x for x in demo["board"] if x != -13) == 0
    assert demo["board"][42] == -13 and demo["board"][48] == 8
    evt = ((0, 47, 48, 0, -1, -1), (1, 41, 42, 0, -1, -1))
    for row, moves in zip(rows, demo["answers"], strict=True):
        assert {(48, x) for x in moves} == exhaustive(b, row, act, 0)[evt]


def test_fixed_policy_must_cover_every_admitted_continuation():
    from scripts import escape_report as audit

    p = route(1, 1, 1)
    assert audit.covers(p, p)
    assert not audit.covers(p, route(1, 1, 1, 1))
    assert not audit.covers(p, route(1, 0, 0))
    assert not audit.covers(p, replace(p, replies={(1,): (0, 1)}))
    assert not audit.covers(replace(p, replies={}), p)
    assert audit.covers(p, replace(p, replies={}))
    with pytest.raises(ValueError, match="unexplained"):
        audit.replay([], {"score": 1, "base": 0, "plans": []})
    with pytest.raises(ValueError, match="changed baseline"):
        audit.replay([[0, 1, 2]], {"plans": [{"at": 0, "old": [1, 3]}]})


def test_136_game_123_escape_before_the_losing_probe(monkeypatch):
    # Saved from the original 119 line. Only own setup and public events.
    row = json.loads(Path(__file__).with_name("escape_123.json").read_text())
    own = [0] * 30 + row["own"]
    first = row["first"]
    events = row["events"]
    assert min(own) == 0 and all(len(e) == 6 for e in events)
    actor = SimpleNamespace(
        search=SimpleNamespace(distribution=lambda ev, h: torch.ones(25, 12) / 12)
    )
    monkeypatch.setattr(ep, "neural_prior", lambda actor, v: [1.0] * len(v.actions))
    v = reconstruct(own, 0, first, events[:150])
    old = tuple(events[150][1:3])
    p = ep.propose(actor, v, old, wide=False)
    assert p and p.cause == "coverage" and p.old.upper == 0
    assert p.new.move == (37, 42) and p.new.covered == 65535
    assert ep.Defence(v).check([p.new.move], 2, True)
    back = reconstruct(own[::-1], 1, first ^ 1, list(map(reverse, events[:150])))
    assert p == ep.propose(actor, back, old)
    for b in ep.draw(
        v, ep.Evidence(v.history, stable_sampling=True), [[1 / 12] * 12] * 25, 13801
    ):
        masked = Simulation(b, v.history).decision()
        assert ep.propose(actor, masked, old) == p
    u = reconstruct(own, 0, first, events[:166])
    assert (8, 3) in ep.Defence(u).guard.probes
    assert ep.Defence(u).check(u.actions, 2, True) == {(8, 13)}
    # Escape doesn't overrule a flag probe. It must act earlier.
    assert ep.propose(actor, u, (8, 3)) is None


def test_136_game_42_reject_commitment_before_it_forces_a_loss():
    row = json.loads(Path(__file__).with_name("escape_42.json").read_text())
    h = row["events"]
    own = [0] * 30 + row["own"]
    v = reconstruct(own, 0, row["first"], h)
    actor = SimpleNamespace(
        search=SimpleNamespace(distribution=lambda ev, h: torch.ones(25, 12) / 12)
    )
    old, new = ep.routes(v, ep.worlds(actor, v), [(32, 30), (32, 34)])
    key = ((0, 32, 34, 0, -1, -1), (1, 15, 50, 0, -1, -1))
    allowed = set(new.replies[key])
    u = reconstruct(own, 0, row["first"], h + list(key))
    lost = ep.Defence(u).check(u.actions, 2, False)
    assert allowed and allowed <= lost
    assert set(u.actions) - lost == {(34, 54)}
    candidate = ep.Plan(v, old, new, "coverage")
    assert ep.refuted(candidate)
    # Releasing the entire choice set cannot bind us to a losing subset.
    unrestricted = replace(new, replies={key: u.actions})
    assert not ep.refuted(replace(candidate, new=unrestricted))
