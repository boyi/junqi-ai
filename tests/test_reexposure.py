"""Public replays only. Neither learned weights nor a real opponent's setup is needed."""

import json
from dataclasses import replace
from pathlib import Path
from random import Random
from types import SimpleNamespace

import pytest
import torch
from junqi._engine import moves

from junqi.challenge119 import reverse
from junqi.envs.game import private_setup, reconstruct, rotate
from junqi.search import advance140, margin, reexposure
from junqi.search.evidence import ORIGINS, Evidence
from junqi.search.sampling import Sampler, opening
from scripts import reexposure_audit as audit
from scripts import reexposure_games as games
from scripts import reexposure_match as trial
from scripts import reexposure_report as report
from scripts.branch_audit import unchanged


def example(name):
    s = json.loads(Path(__file__).with_name(name + ".json").read_text())
    return [0] * 30 + s["own"], s["first"], s["prefix"], s["line"], tuple(s["old"])


def army(v, seed=1):
    sampler = Sampler(Evidence(v.history), [[1.0] * 12 for _ in ORIGINS])
    b = opening(v)
    for k, r in sampler.draw(Random(seed)).items():
        b[k] = -r
    return b


def reference(monkeypatch, name):
    _, _, h, line, m = example(name)
    first = tuple(line[0][1:3])
    second = (38, 39) if name == "reexposure" else (53, 48)

    def prior(actor, v):
        preferred = first if len(v.history) == len(h) else second
        return [float(a == preferred) for a in v.actions]

    monkeypatch.setattr(margin, "neural_prior", prior)
    actor = SimpleNamespace(
        search=SimpleNamespace(distribution=lambda *_: torch.ones(25, 12))
    )

    def step(own, seat, f, events, state):
        raw = m if len(events) == len(h) else tuple(line[2][1:3])
        return rotate(raw, seat), advance140.State()

    return SimpleNamespace(actor=actor, step=step), first, second


@pytest.mark.parametrize("name", ["reexposure", "margin_chase"])
@pytest.mark.parametrize("mode", ["once", "mover", "all"])
def test_two_distinct_ways_to_lose_an_officer(name, mode, monkeypatch):
    # 162-110: step into a new threat. 158-22: opponent follows the brigadier.
    own, f, h, line, _ = example(name)
    base, m1, m2 = reference(monkeypatch, name)
    candidate = reexposure.Player(base, mode=mode)
    root = reconstruct(own, 0, f, h)
    v = reconstruct(own, 0, f, h + line[:2])
    expected = (
        m2
        if mode == "all" or (name == "reexposure" and mode == "mover")
        else tuple(line[2][1:3])
    )
    for k in range(3):
        board = army(v, k)
        for a, b in zip(
            unchanged(root, board, f, h),
            unchanged(v, board, f, h + line[:2]),
            strict=True,
        ):
            raw, z = candidate.step(*a)
            assert rotate(raw, a[1]) == m1
            assert bool(z.follow) == (mode != "once") and z.spent
            raw, end = candidate.step(*b, z)
            assert rotate(raw, b[1]) == expected
            assert end == reexposure.State(spent=True)
            assert candidate.step(*b, end)[0] == base.step(*b, None)[0]


def test_expiry_and_interruption(monkeypatch):
    own, f, h, line, old = example("reexposure")
    base, _, _ = reference(monkeypatch, "reexposure")
    player = reexposure.Player(base)
    _, z = player.step(own, 0, f, h)
    with pytest.raises(ValueError, match="history"):
        player.step(own, 0, f, h, z)
    busy = advance140.State(early=True)
    assert player.step(own, 0, f, h, reexposure.State(busy)) == (
        old,
        reexposure.State(spent=True),
    )
    base.step = lambda *_: (tuple(line[2][1:3]), busy)
    assert player.step(own, 0, f, h + line[:2], z) == (
        tuple(line[2][1:3]),
        reexposure.State(busy, True),
    )


def test_mask_and_policy_validation():
    own, f, h, _, old = example("reexposure")
    v = reconstruct(own, 0, f, h)
    i = v.board.index(-13)
    b = list(v.board)
    b[i] = -9
    with pytest.raises(ValueError, match="unmasked"):
        reexposure.exposed_mover(None, replace(v, board=tuple(b)), old, old)
    with pytest.raises(ValueError, match="unknown"):
        reexposure.Player(None, mode="stale")


@pytest.mark.parametrize(
    "back,expected", [(0, True), (6, True), (8, False), (9, False), (10, False)]
)
def test_referee_checks_actual_recapture_and_bomb_trades(back, expected):
    board = [0] * 60
    board[30], board[31], board[32] = -8, 7, back
    assert ((30, 31) in audit.free(board, moves(board, 1))) == expected


def test_referee_excludes_bomb_or_mutual_trade():
    b = [0] * 60
    b[30:33] = [-10, 7, -7]
    assert audit.free(b, moves(b, 1)) == set()


def test_transfer_is_based_on_identity_before_the_move():
    assert report.targets({(29, 35), (31, 36)}, (30, 35)) == {30, 36}


def test_exchanging_assignments_is_not_duplicating_results():
    own, f, h, _, _ = example("reexposure")
    v = reconstruct(own, 0, f, h)
    b = army(v)
    g = {"group": "163", "game": 1, "board": b, "first": f, "events": h, "score": 1}
    a, c = (trial.role(g, s) for s in (0, 1))
    assert a["board"] != c["board"]
    assert (a["score"], c["score"]) == (1, 0)
    assert c["events"] == [list(reverse(e)) for e in h]
    assert trial.role(c, 1)["board"] == b
    assert games.orient(c["board"], c["first"], c["events"], 1) == (b, f, h)
    assert private_setup(b, 0) == own


def test_game_isolates_setups_and_plan_state():
    b = army(reconstruct(example("reexposure")[0], 0, *example("reexposure")[1:3]))

    class Rule:
        def step(self, own, side, first, events, pending):
            assert own == private_setup(b, side)
            total = sum(e[0] == side for e in events)
            assert pending == ((side, total) if total else None)
            v = reconstruct(own, side, first, events)
            return rotate(v.actions[0], side), (side, total + 1)

    h, y = games.game((Rule(), Rule()), b, 0)
    assert games.ev.arena.result(b, 0, h) == y
    assert list(audit.audit(b, 0, h))
    with pytest.raises(ValueError, match="unfinished"):
        list(audit.audit(b, 0, h[:-1]))
    h[0][3] = 9
    with pytest.raises(ValueError):
        list(audit.audit(b, 0, h))


def replay_case(n):
    records = json.loads(Path(__file__).with_name("reexposure_pair.json").read_text())
    s = records[str(n)]
    own, f, h, line = [0] * 30 + s["own"], s["first"], s["prefix"], s["line"]
    v = reconstruct(own, 0, f, h)
    return own, f, h, line, v, tuple(line[0][1:3])


@pytest.mark.parametrize("n", [11, 116])
def test_both_see_the_loss_from_different_observations(n):
    from junqi.search.clean_capture import available, conceded
    from junqi.search.guard import Guard
    from junqi.search.rescue import Defence
    from scripts.reexposure_proof import trace

    own, f, h, line, v, m = replay_case(n)
    d = Defence(v)
    take = tuple(line[1][1:3])
    assert take in conceded(d.guard, m)
    assert (d.check(v.actions, 3, False) == set(v.actions)) == (n == 11)
    if n == 116:
        assert (31, 36) in v.actions and not conceded(d.guard, (31, 36))
    detected = []
    # Each sampled opponent knows a different private setup. Even though
    # the public history is identical, they need not all recognize the win.
    for k in range(3):
        b = army(v, k)
        assert private_setup(b, 0) == own
        w = reconstruct(private_setup(b, 1), 1, f, h + line[:1])
        seen = available(Guard(w, Evidence(w.history)))
        own_alert = dict(trace(own, 0, f, h + line[:1]))[len(h)][1]
        assert take in own_alert
        detected.append(rotate(take, 1) in seen)
        r = dict(trace(private_setup(b, 1), 1, f, h + line[:2]))[len(h) + 1]
        assert (take in r[0]) == detected[-1]
        board = games.Game(b, f)
        for e in h + line[:1]:
            assert board.step(tuple(e[1:3])) == e
        assert take in audit.free(
            board.get_global_state()[0], board.get_legal_actions()
        )
    assert any(detected) and not all(detected)


@pytest.mark.parametrize(
    "ranks,backup,expected",
    [
        ({7, 8}, 0, True),
        ({6, 8}, 0, False),
        ({7, 8, 10}, 0, False),
        ({7, 8}, 7, False),
        ({7, 8}, 10, False),
        ({8, 9}, 7, True),
    ],
)
def test_all_compatible_ranks_must_survive(ranks, backup, expected):
    from junqi.search.clean_capture import threats

    board = [0] * 60
    board[30:33] = [-min(ranks), 6, backup]
    assert ((30, 31) in threats(board, {30: ranks})) == expected


def test_attacker_proof_excludes_an_unseen_bomb():
    from junqi.search.clean_capture import available

    b = [0] * 60
    b[30:33] = [9, -3, -2]
    g = SimpleNamespace(possible=b, legal={(30, 31)}, known={31: {3, 5}, 32: {2, 8}})
    assert available(g) == {(30, 31)}
    g.known[32].add(10)
    assert not available(g)
    g.known[32] = {2}
    g.known[31].add(9)
    assert not available(g)


def test_catching_a_quiet_pursuit_before_the_last_exit_closes(monkeypatch):
    from junqi.search import pursuit_trap
    from junqi.search.guard import Guard

    _, f, h, _, v, m = replay_case(4)
    g = Guard(v, Evidence(v.history))
    assert pursuit_trap.traps(g, m)
    expected = (31, 26)
    assert not pursuit_trap.traps(g, expected)
    bot = SimpleNamespace(
        search=SimpleNamespace(distribution=lambda *_: torch.ones(25, 12))
    )
    monkeypatch.setattr(
        pursuit_trap,
        "neural_prior",
        lambda a, u: [float(x == expected) for x in u.actions],
    )
    base = SimpleNamespace(
        actor=bot, step=lambda own, s, *a: (rotate(m, s), advance140.State())
    )
    for cls in (pursuit_trap.Player, pursuit_trap.Combined, pursuit_trap.Buffer):
        player = cls(base)
        for k in range(3):
            for args in unchanged(v, army(v, k), f, h):
                raw, post = player.step(*args)
                assert rotate(raw, args[1]) == expected
                assert post == advance140.State()
                busy = advance140.State(warned=True)
                assert rotate(player.step(*args, busy)[0], args[1]) == m


def test_malformed_pairs_cannot_enter_score():
    g = {"group": "163", "game": 1, "first": 1, "side": 0, "events": [], "score": 1}
    r = dict(g, base=1)
    assert all(y == 1 for _, y in report.unpack(g, r).values())
    for bad in ({"side": 1}, {"again": 0}, {"base": 0}, {"ply": 0}, {"line": []}):
        with pytest.raises(ValueError):
            report.unpack(g, {**r, **bad})


def test_confirmation_uses_its_own_schedule(tmp_path):
    a, b = list(games.jobs()), list(games.jobs(games.CONFIRM))
    assert len(a) == len(b) == 128
    assert not {tuple(r[2]) for r in a}.intersection(tuple(r[2]) for r in b)
    row = dict(zip(("group", "game", "board", "first"), a[0], strict=True))
    path = tmp_path / "swapped"
    path.write_text(json.dumps(dict(row, group=b[0][0])))
    with pytest.raises(ValueError, match="different opening"):
        list(games.stream(path))
    with pytest.raises(ValueError, match="unknown cohort"):
        list(games.jobs(("162",)))


@pytest.mark.parametrize(
    "extra", [{"blocked": False}, {"suffix": []}, {"score": 1}, {"edits": []}]
)
def test_missing_trajectory_cannot_be_scored_as_unchanged(extra, tmp_path, monkeypatch):
    from scripts.reexposure_strict import report as score

    row = {"group": "163", "game": 1, "first": 1, "side": 0}
    g = dict(row, events=[], score=1)
    path = tmp_path / "result"
    path.write_text(json.dumps({**row, **extra}))
    monkeypatch.setattr(trial, "source", lambda _: [(g, None)])
    with pytest.raises(ValueError, match="invalid treatment"):
        score(path, None)
