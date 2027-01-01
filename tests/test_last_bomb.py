"""The last bomb may seek shelter only through the same masked information set."""

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from junqi._engine import Game, moves
from test_attack_cost import army, fake

from junqi.envs.game import reconstruct, rotate
from junqi.search import advance140
from junqi.search import last_bomb as bomb
from junqi.search.evidence import Evidence
from junqi.search.guard import after
from scripts import (
    last_audit,
    last_belief,
    last_fork,
    last_match,
    last_report,
    last_shadow,
)
from scripts.branch_audit import unchanged


@pytest.fixture
def root():
    r = json.loads(Path(__file__).with_name("chase_bombs.json").read_text())
    own, h, m = [0] * 30 + r["own"], r["h"], tuple(r["old"])
    return own, h, m, reconstruct(own, 0, 0, h)


def player(monkeypatch, v, m):
    base = fake(m)
    base.base = SimpleNamespace(nets=None)
    boards = [army(v, k) for k in range(bomb.SAMPLES)]

    def sample(actor, nets, view, *, count, seed):
        assert actor is base.actor and view == v
        assert (count, seed) == (24, 16601)
        return boards

    monkeypatch.setattr(bomb.paired_reserve, "sample", sample)
    monkeypatch.setattr(bomb, "neural_prior", lambda _, u: [1] * len(u.actions))
    return bomb.Player(base), boards


def test_keep_contact_on_both_seats(root, monkeypatch):
    _, h, m, v = root
    bot, worlds = player(monkeypatch, v, m)
    plan = bomb.propose(bot.base, v, m)
    assert plan == bomb.Offer((37, 36), True, 19)
    assert last_report.contact(v, m, plan.move)
    assert not last_report.contact(v, m, (37, 42))
    assert not any(j == 36 for _, j in moves(after(list(v.board), *plan.move), 1))
    assert len({b[27] for b in worlds}) >= 3
    for b in worlds[:4]:
        for args in unchanged(v, b, 0, h):
            assert bot.step(*args) == (rotate(plan.move, args[1]), advance140.State())


@pytest.mark.parametrize(
    "contact,votes,accepted",
    [
        (True, 5, ()),
        (True, 6, ("contact", "retreat")),
        (True, 12, bomb.MODES),
        (False, 11, ()),
        (False, 12, ("retreat",)),
        (False, 24, ("retreat",)),
    ],
)
def test_thresholds(contact, votes, accepted):
    q = bomb.Offer((37, 36), contact, votes)
    assert tuple(k for k in bomb.MODES if q.choose(k)) == accepted
    with pytest.raises(ValueError):
        q.choose("bad")
    with pytest.raises(ValueError):
        bomb.Player(fake((37, 32)), mode="bad")


def test_exclude_trapped_pieces_and_earlier_bomb(root):
    own, h, m, v = root
    assert bomb.eligible(v.board, m)
    before = reconstruct(own, 0, 0, h[:4])
    assert not bomb.eligible(before.board, (39, 19))
    b = list(v.board)
    b[58] = 10
    assert bomb.last(b, 37) and not bomb.last(b, 58)
    b[58] = 9
    assert bomb.highest(b) == 8
    b[37], b[36] = 0, 10
    assert not bomb.eligible(b, (36, 32))
    b[37], b[36] = 10, 9
    assert not bomb.eligible(b, m)
    b[36] = 0
    assert not bomb.eligible(b, (37, 1))


def test_only_other_live_officers_count():
    b = [0] * 60
    b[25], b[27], b[3] = -7, -9, -8
    at = {34: 25, 36: 27, 3: 3}
    assert bomb.missed(b, at, 34, 8)
    assert not bomb.missed(b, at, 36, 8)
    assert not bomb.missed(b, {34: 25, 3: 3}, 34, 7)
    b[27] = -10
    assert not bomb.missed(b, at, 34, 7)
    b[27], b[25] = -9, -8
    assert not bomb.missed(b, at, 34, 7)


def test_reject_bad_inputs(root, monkeypatch):
    _, _, m, v = root
    agent, boards = player(monkeypatch, v, m)
    bad = list(v.board)
    bad[32] = -9
    with pytest.raises(ValueError, match="unmasked"):
        agent.change(replace(v, board=tuple(bad)), m)
    with pytest.raises(ValueError, match="illegal"):
        agent.change(v, (m[0], m[0]))
    boards.pop()
    with pytest.raises(ValueError, match="incomplete"):
        agent.change(v, m)


def test_keep_commitments(root, monkeypatch):
    own, h, m, v = root
    agent, _ = player(monkeypatch, v, m)
    state = advance140.State(warned=True)
    assert agent.step(own, 0, 0, h, state)[0] == m
    agent.base.step = lambda *_: (m, state)
    assert agent.step(own, 0, 0, h) == (m, state)


def test_no_offer_if_unsafe(root, monkeypatch):
    _, _, m, v = root
    assert bomb.propose(None, replace(v, quiet=60), m) is None
    assert bomb.assess(None, replace(v, actions=(m,)), m)[0] == "no_camp"
    monkeypatch.setattr(bomb, "conceded", lambda *_: True)
    assert bomb.assess(None, v, m)[0] == "unsafe"
    monkeypatch.setattr(bomb, "conceded", lambda *_: False)
    monkeypatch.setattr(bomb.pursuit, "screen", lambda *_: set())
    assert bomb.assess(None, v, m)[0] == "screen"
    monkeypatch.setattr(bomb.pursuit, "screen", lambda *a: a[-1])
    monkeypatch.setattr(bomb.Defence, "check", lambda *_: set())
    assert bomb.assess(None, v, m)[0] == "defence"


def test_scan_stops_before_current_outcome(root):
    own, h, m, v = root
    seen = []

    def change(view, action):
        seen.append((view, action))
        return 37, 36

    assert not last_match.scan(change, own, 0, h)
    # No reads past the coordinates of the proposed move.
    assert last_match.scan(change, own, 0, [*h, [0, *m]])
    assert seen == [(v, m)]


def test_referee_and_player_are_separate(root):
    _, h, m, v = root
    b = army(v, 0)
    env = Game(b, 0)
    for event in h:
        assert env.step(tuple(event[1:3])) == event
    line = h + [env.step(m)]
    r = last_audit.depletion(b, 0, line)
    assert r["victim"] == -b[Evidence(v.history).at[m[1]]] == 8
    assert r["top"] == 8 and not r["passive"]
    assert (r["lo"], r["hi"]) == (3, 9)
    assert last_audit.depletion(b, 0, h) is None
    assert not last_shadow.substitutes(v, m[1])["certain_removal"]
    with pytest.raises(ValueError, match="battle"):
        last_audit.depletion(b, 0, [*h, [0, *m, 1, -1, -1]])
    with pytest.raises(ValueError, match="unfinished"):
        last_audit.attacks(b, 0, line, 6, 8)


@pytest.mark.parametrize("bad", [(37, 32), (44, 38), (37, 39), (37, 11)])
def test_certificate_needs_legal_camp_for_same_bomb(root, bad):
    _, _, m, v = root
    with pytest.raises(ValueError, match="bomb"):
        last_report.contact(v, m, bad)


def test_calibration_input_stops_before_battle_and_uses_origins(root, monkeypatch):
    own, h, m, v = root
    agent, boards = player(monkeypatch, v, m)
    assert last_belief.opportunity(own, 0, h + [[0, *m]]) == (v, m)
    p = last_belief.predict(agent.base, v, m)
    assert p["moved"] and not p["certain"]
    assert p["equal"] == 1 / 7
    assert p["miss"] == 19 / 24
    assert p["marshal"] == 5 / 24
    boards.pop()
    with pytest.raises(ValueError, match="wrong number"):
        last_belief.predict(agent.base, v, m)


def test_brier_and_bins():
    rows = [
        {
            "marshal": 0.5,
            "equal": 0.25,
            "miss": miss,
            "is_marshal": True,
            "missed": False,
            "moved": False,
            "certain": False,
        }
        for miss in (0, 0.25, 0.5)
    ]
    s = last_belief.report(rows)
    assert s["moved"] == {"n": 0}
    assert s["likely_marshal"]["n"] == 3
    assert s["all"]["marshal_brier"] == 0.25
    assert s["all"]["equal_brier"] == 0.5625
    assert all(s[k]["n"] == 1 for k in ("low", "medium", "high"))


def test_referee_counts_passive_loss(root):
    _, h, _, v = root
    b = army(v, 0)
    env = Game(b, 0)
    for event in h:
        assert env.step(tuple(event[1:3])) == event
    line = [*h, env.step((44, 19)), env.step((32, 37))]
    r = last_audit.depletion(b, 0, line)
    assert r["t"] == 7 and r["passive"]
    assert r["victim"] == -b[27] and r["top"] == 8


def test_validate_reference_keys_and_retained_camp(root):
    own, h, _m, v = root
    g = {
        "group": "sample",
        "game": 1,
        "side": 0,
        "first": 0,
        "board": own,
        "events": h,
        "score": 1,
    }
    row = {"group": "sample", "game": 1, "side": 0, "first": 0}
    assert last_report.result(g, row, "contact") == (h, 1, 0)
    with pytest.raises(ValueError, match="misaligned"):
        last_report.result(g, dict(row, side=1), "contact")
    with pytest.raises(ValueError, match="incomplete"):
        last_report.result(g, dict(row, score=0), "contact")
    with pytest.raises(ValueError, match="invalid bomb"):
        last_report.contact(v, (44, 19), (44, 38))


def test_fork_changes_which_flank_is_open(root, monkeypatch):
    _, _, m, v = root
    bot, _ = player(monkeypatch, v, m)
    assert bot.change(v, m) == (37, 36)
    assert last_fork.other_camp(v, m) == (37, 38)
    assert bomb.exits(v, m, (37, 36)) == {33}
    assert bomb.exits(v, m, (37, 38)) == {31}
    assert bomb.Covered(bot.base).change(v, m) is None
    monkeypatch.setattr(bomb, "exits", lambda *_: set())
    assert bomb.Covered(bot.base).change(v, m) == (37, 36)


@pytest.mark.parametrize(
    "votes,contact", [(0, True), (8, True), (19, True), (19, False)]
)
def test_reuse_requires_identical_approved_and_rejected_choices(
    root, monkeypatch, votes, contact
):
    _, _, m, v = root
    base = fake(m)
    monkeypatch.setattr(last_match.games.ev.web, "player", base, raising=False)
    table = bomb.Offer((37, 36), contact, votes)
    monkeypatch.setattr(bomb, "propose", lambda *_: table)
    calls = []

    def run(job, *, policy, scan):
        bot = policy(base)
        calls.append(1)
        return bot.change(v, m)

    monkeypatch.setattr(last_match.strict, "run", run)
    independent = last_match.run(None, separate=True)
    assert len(calls) == 4
    calls.clear()
    assert last_match.run(None) == independent
    assert len(calls) == len(set(independent.values()))
    assert independent["covered"] is None
    assert set(last_match.run(None, original=True)) == set(bomb.MODES)
