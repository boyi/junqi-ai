import json
from collections import Counter
from random import Random

import pytest
from junqi._engine import Game

from junqi.envs.game import BOARD, RULES, deal
from scripts import duel_report as report


def start(uid="a", side=0, first=0):
    return {
        "consent": 1,
        "participant": uid * 32,
        "side": side,
        "first": first,
        "model": "TACTIC-061",
        "weights": "digest",
        "code": "build",
        "board": BOARD,
        "rules": RULES,
    }


def add(folder, *items):
    for i, item in enumerate(items):
        (folder / f"{i}.json").write_text(json.dumps(item))


def read(folder):
    return report.summarize(folder, "TACTIC-061", "digest", "build")


def test_no_consent_or_incompatible_version_is_not_evidence(tmp_path):
    r = start()
    add(
        tmp_path,
        *(
            dict(r, **{k: x})
            for k, x in [
                ("consent", True),
                ("consent", 0),
                ("model", "other"),
                ("code", "next"),
                ("weights", "previous"),
                ("rules", "previous"),
                ("board", "other"),
            ]
        ),
    )
    data = read(tmp_path)
    assert data["started"] == data["browsers"] == 0
    assert data["lower95"] is data["balanced_lower95"] is data["matched_score"] is None
    for key, value in (("first", True), ("participant", "x"), ("side", 2)):
        add(tmp_path, dict(r, **{key: value}))
        with pytest.raises(ValueError, match="invalid browser"):
            read(tmp_path)


def test_balance_by_browser_starter_and_side_and_count_missing_as_zero(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(report, "review", lambda r: Counter(games=1))

    def result(uid, side, first, winner):
        return dict(start(uid, side, first), result=[winner, "flag"])

    add(
        tmp_path,
        result("a", 0, 0, 1),
        result("a", 0, 0, 1),
        result("a", 1, 0, 1),
        result("a", 1, 1, 0),
        result("a", 0, 1, 0),
        result("b", 0, 0, 1),
        result("b", 1, 0, 2),
        result("c", 0, 0, 1),
        result("c", 1, 1, 0),  # same relative initiative, never match
        start("d"),
        start("a", 0, 0),
    )
    d = read(tmp_path)
    assert d["browsers"] == 4 and d["completed"] == 9 and d["unfinished"] == 2
    assert d["ai_first"] == {"n": 3, "score": 1 / 6}
    assert d["ai_second"] == {"n": 6, "score": 1}
    assert d["matched_browsers"] == 2 and d["matched_strata"] == 3
    assert d["matched_score"] == pytest.approx((0.5 + 0.75) / 2)
    assert d["browser_score"] == pytest.approx((3 / 6 + 0.75 + 1 + 0) / 4)
    assert d["balanced_score"] == pytest.approx(
        ((1 / 3 + 0.5) / 2 + 0.75 + 0.5 + 0) / 4
    )
    assert d["lower95"] == d["balanced_lower95"] == 0
    assert "participant" not in json.dumps(d) and "a" * 32 not in json.dumps(d)


def play(side):
    r = start(side=side, first=1)
    rng = Random(27)
    initial = deal(rng, "dev")
    g = Game(initial, 1)
    events = []
    while not g.is_terminal():
        events.append(g.step(rng.choice(g.get_legal_actions())))
    players = ["a", "a"]
    players[side] = "human"
    return dict(r, initial=initial, events=events, result=g.result(), players=players)


@pytest.mark.parametrize("side", [0, 1])
def test_verify_end_and_feed_only_prefixes_to_auditor(tmp_path, side, monkeypatch):
    r = play(side)
    seen = []

    def spy(v, m):
        assert all(x >= 0 or x in (-12, -13) for x in v.board)
        assert m in v.actions
        seen.append(len(v.history))
        return Counter(decisions=1, entered_camp=1)

    monkeypatch.setattr(report, "assess", spy)
    add(tmp_path, r)
    d = read(tmp_path)
    assert seen == [i for i, e in enumerate(r["events"]) if e[0] != side]
    assert d["audit"]["decisions"] == len(seen)
    loss = list(r["result"]) == [side, "flag"]
    assert d["audit"]["entered_camp_before_flag_loss"] == (2 if loss else 0)
    for corrupted in (
        dict(r, players=r["players"][::-1]),
        dict(r, result=[9, "flag"]),
        dict(r, events=r["events"][:-1], result=[]),
    ):
        add(tmp_path, corrupted)
        with pytest.raises(ValueError):
            read(tmp_path)
