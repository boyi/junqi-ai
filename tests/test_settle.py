"""Frozen machine decisions. Only a friendly half and a public prefix are stored."""

import json
from dataclasses import asdict, replace
from itertools import product
from pathlib import Path

import pytest
import torch

from junqi import challenge119, challenge140
from junqi.envs.game import reconstruct
from junqi.search import outlast, settle
from junqi.search import rescue_check as fast
from scripts import horizon_archive as archive
from scripts import horizon_eval as ev
from scripts import horizon_games as groups
from scripts import horizon_probe as probe
from scripts import horizon_report as report
from scripts import horizon_study as study
from scripts import horizon_verify as verify

ROOT = Path(__file__).parents[1]
FROZEN = pytest.mark.skipif(
    not all((ROOT / name).is_file() for name in challenge119.FILES),
    reason="frozen opponent",
)


def case(key="150-86"):
    row = json.loads((ROOT / "tests/settle152.json").read_text())[key]
    a = row["offer"]
    q = outlast.Rescue(tuple(a["old"]), tuple(a["move"]), a["choices"], a["extra"])
    return [0] * 30 + row["own"], row["first"], row["events"], q


def test_settled_both_replies_and_horizon():
    quiet = ([False] * 6, False)
    fought = ([False, True, False, False], False)
    recent = ([False, False, True, False], False)
    done = ([True], True)
    assert settle.settled(2, [done, done])
    assert not settle.settled(4, [fought, quiet])
    assert not settle.settled(6, [quiet, quiet])
    assert settle.settled(6, [quiet, fought])
    assert settle.settled(6, [fought, quiet])
    assert not settle.settled(8, [fought, recent])
    assert settle.settled(8, [done, quiet])
    assert not settle.settled(10, [recent, done])
    assert settle.settled(12, [recent, done])


def test_terminal_leaves_and_paired_average(monkeypatch):
    x = (11, 12)

    def predict(models, rows):
        assert rows == [x]
        return torch.tensor([[0.0, 0.5, 0.5]])

    monkeypatch.setattr(settle.value, "predict", predict)
    assert settle.gain(None, [(0.0, 1.0)] * 12) == 1
    assert settle.gain(None, [(1.0, 0.5)] * 12) == -0.5
    assert settle.gain(None, [(0.5, x), (x, 1.0)] * 6) == 0.25
    with pytest.raises(ValueError, match="incomplete"):
        settle.gain(None, [(0.0, 1.0)] * 11)


@pytest.mark.parametrize(
    "why,ok,delta,answer",
    [
        ("contact", True, -1, True),
        ("contact", False, 1, False),
        ("extend", True, 0.0, False),
        ("extend", True, 0.1, True),
        ("extend", False, 0.6, False),
        ("extend", True, -0.1, False),
    ],
)
def test_direct_check_does_not_undo_terminal_comparisons(why, ok, delta, answer):
    assert settle.confirmed(why, ok, delta) is answer


@pytest.mark.parametrize("key", ["149-81", "150-86", "151b-24"])
def test_dedicated_perspective_and_no_future(key, monkeypatch):
    own, f, h, q = case(key)
    v = reconstruct(own, 0, f, h)
    w = reconstruct(own[::-1], 1, 1 - f, list(map(challenge119.reverse, h)))
    assert w == v
    assert {q.move, q.old} <= set(v.actions)

    def predict(models, x):
        assert x == [settle.value.direct(v, m) for m in (q.old, q.move)]
        return torch.tensor([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])

    monkeypatch.setattr(settle.value, "predict", predict)
    assert settle.direct(None, w, q) == 0.5
    with pytest.raises(ValueError, match="unmasked"):
        settle.evaluate(
            None,
            None,
            None,
            replace(v, board=tuple(-7 if p == -13 else p for p in v.board)),
            q,
        )
    with pytest.raises(ValueError, match="identical"):
        settle.evaluate(None, None, None, v, replace(q, old=q.move))


@FROZEN
def test_full_decision_invariant_to_hidden_substitution_and_order(monkeypatch):
    torch.set_num_threads(1)
    base = challenge140.load()[1].player
    own, f, h, q = case()
    v = reconstruct(own, 0, f, h)
    assert outlast.propose(base.actor, v, q.old) == q
    sample = settle.paired.sample
    boards = sample(base.actor, base.base.nets, v, count=2)
    assert boards[0] != boards[1]
    for b in boards:
        for args in ev.audit.unchanged(v, b, f, h):
            u = reconstruct(*args)
            assert u == v and sample(base.actor, base.base.nets, u, count=2) == boards
    monkeypatch.setattr(settle.paired, "COUNT", 2)
    monkeypatch.setattr(settle.paired, "sample", lambda *a, **kw: boards)
    monkeypatch.setattr(settle.search, "gain", lambda _: 0.9)
    monkeypatch.setattr(settle.tempo, "capture", lambda *args: False)
    net = settle.value.Net(3).eval()
    with torch.no_grad():
        for p in net.parameters():
            p.zero_()
    args = (base.actor, base.base.nets, [net], v, q)
    verdict = settle.evaluate(*args, audit=ev.Mirror(f, h, v, q))
    assert verdict.reason == "extend" and verdict.previous and len(verdict.depths) == 2
    assert verdict == settle.evaluate(*args, backwards=True)


@FROZEN
@pytest.mark.parametrize("name,expected", [("140b-52", False), ("151-96", True)])
def test_contact_retains_both_opposite_emergency_decisions(name, expected):
    torch.set_num_threads(1)
    base = challenge140.load()[1].player
    row = json.loads((ROOT / "tests/quiet151.json").read_text())[name]
    v = reconstruct([0] * 30 + row["own"], 0, row["first"], row["events"])
    q = outlast.propose(base.actor, v, tuple(row["old"]))
    result = settle.evaluate(base.actor, base.base.nets, None, v, q)
    assert result.reason == "contact"
    assert result.previous is result.accept is expected


def test_verdict_validation_and_rejection():
    d = {"group": "150", "game": 86, "at": 73, "seed": 15001, "offer": {}}
    z = dict(
        d, **asdict(settle.Verdict("extend", True, False, 1, 0.04, -0.1, (6,) * 12))
    )
    report.validate(d, z, 15001)
    for changes in (
        {"depths": [6] * 9},
        {"hits": 6},
        {"accept": True},
        {"short": float("nan")},
        {"seed": 15002},
    ):
        with pytest.raises(ValueError):
            report.validate(d, z | changes, 15001)
    assert report.selections(z, -0.01) == {
        "151": True,
        "adaptive": False,
        "direct_check": False,
        "both": False,
    }


def test_splits_and_mixed_labels(tmp_path):
    assert groups.layouts() == [816, 1104, 96]
    wrong = tmp_path / "wrong"
    wrong.write_text(
        json.dumps([{"group": "a", "game": 1}, {"group": "b", "game": 1}]) + "\n"
    )
    with pytest.raises(ValueError, match="different games"):
        next(ev.rows(wrong))
    with pytest.raises(ValueError):
        list(archive.validate("fresh", []))
    with pytest.raises(ValueError, match="incompatible"):
        study.enhance("<article>")


def test_human_screen_replays_only_own_turns(monkeypatch):
    own, f, h, q = case()
    monkeypatch.setattr(
        outlast, "propose", lambda _, v, m: q if len(v.history) == len(h) else None
    )
    calls = []

    def gate(actor, v, offer):
        assert v == reconstruct(own, 0, f, h)
        calls.append(offer)
        return True

    a = probe.screen(own, f, h + [[0, *q.old, 0, -1, -1]], None, gate)
    b = probe.screen(
        own, f, h + [[0, *q.old, 0, -1, -1], [1, 59, 54, 0, -1, -1]], None, gate
    )
    assert a == b and a["offered"] == a["selected"] == 1 and calls == [q, q]


def test_unoffered_game_unchanged():
    assert verify.verify(({"group": "152", "game": 1, "score": 0.5}, {})) == [
        "152",
        1,
        None,
        False,
        0.5,
    ]


def test_majority_shortcut_matches_all_4096_reply_masks():
    for flags in product((False, True), repeat=12):
        assert fast.urgent(iter(flags), 12) == (sum(flags) >= 6)
    assert fast.urgent(iter([True] * 6), 12)
    assert not fast.urgent(iter([False] * 7), 12)
    with pytest.raises(ValueError, match="incomplete"):
        fast.urgent(iter([False] * 6), 12)


@pytest.mark.parametrize(
    "direct,hits,run", [(0.1, 0, True), (0, 5, False), (-0.1, 6, True)]
)
def test_direct_gate_can_only_skip_unnecessary_nonurgent_trials(
    monkeypatch, direct, hits, run
):
    own, f, h, q = case()
    v = reconstruct(own, 0, f, h)
    monkeypatch.setattr(settle.tempo, "routes", lambda *_: (4, 4))
    monkeypatch.setattr(settle, "direct", lambda *_: direct)
    monkeypatch.setattr(fast.paired, "sample", lambda *args, **kwargs: [None] * 12)
    monkeypatch.setattr(
        fast, "contacts", lambda *_: iter([True] * hits + [False] * (12 - hits))
    )
    calls = []

    def contact(*_):
        calls.append(True)
        return True

    monkeypatch.setattr(settle.tempo.Contact, "__call__", contact)
    assert fast.Direct(None, None)(None, v, q) is run
    assert bool(calls) == run


def test_timing_archive_must_use_the_actual_third_defence(monkeypatch):
    own, f, h, q = case()
    g = {
        "group": "150",
        "game": 86,
        "board": own,
        "first": f,
        "events": h + [[0, *q.old, 0, -1, -1]],
        "score": 0.5,
    }
    r = {
        "group": "150",
        "game": 86,
        "base": 0.5,
        "at": len(h),
        "score": 0.0,
        "offer": {"old": list(q.old), "move": list(q.move)},
    }
    monkeypatch.setattr(groups.prev, "schedule", lambda _: [("150", 86, own, f)])
    monkeypatch.setattr(groups.games.ev.arena, "result", lambda *_: 0.5)
    with pytest.raises(ValueError, match="third defence"):
        list(archive.validate("history", [(g, r | {"suffix": []})]))
    verified = r | {"changed": False}
    assert list(archive.validate("history", [(g, verified)])) == [(g, verified)]
