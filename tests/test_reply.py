"""Regression checks for 042's masked teacher, paired labels and shared search."""

import json
from random import Random

import pytest
from test_probe import CASES, WEB, paired, view

from junqi.agents.inference import probabilities
from junqi.envs.game import replay
from junqi.models.policy import load_actor
from junqi.search.probe import WIDTH
from junqi.search.tree import Simulation
from scripts.build_verified import build
from scripts.fit_probe import fit
from scripts.probe_replay import holdout
from scripts.reply_labels import evaluate
from scripts.reply_pairs import ARMS, Shared, openings, play_board, summary
from scripts.teach_probe import guide


def test_teachers_share_positions_and_change_only_labels(tmp_path):
    x = [1.0] + [0.0] * (WIDTH - 1)
    row = {
        "game": 1,
        "ply": 1,
        "move": [5, 6],
        "alt": [5, 11],
        "boards": ["a", "b"],
        "x": x,
        "trace": [[]] * 4,
        "score": [1, 0, 0, 1],
        "quick": [0, 1, 1, 0],
    }
    sample = tmp_path / "train"
    check = tmp_path / "check"
    sample.write_text(json.dumps(row))
    check.write_text(json.dumps(dict(row, boards=["c", "d"])))
    assert fit([sample], check)["delta"] == [-1, 1]
    assert fit([sample], check, quick=True)["delta"] == [1, -1]
    with pytest.raises(ValueError, match="overlapping"):
        fit([sample], sample, quick=True)
    results = evaluate([row], [row], {})
    assert results["reply"]["mse"] == 0
    assert results["quick"]["mse"] == 4
    with pytest.raises(ValueError, match="different positions"):
        evaluate([row], [dict(row, trace=[])], {})


def test_replay_keeps_boards_initiative_and_scores_paired():
    board = next(openings(Random(62), 0, False, True))

    def first_move(v):
        return dict.fromkeys((*ARMS, "old"), v.actions[0])

    rows = [list(play_board(0, board, first, first_move)) for first in (0, 1)]
    for first, group in enumerate(rows):
        assert len(group) == 6
        for i, (name, table) in enumerate(group):
            assert table.first == first
            assert table.players.index("new") == i // 3
            assert name == ARMS[i % 3]
            assert table.initial == board
            assert table.events == group[0][1].events
            replay(table.record())
    res = summary({"reply": [1] * 32, "quick": [0] * 32, "prior": [1] * 32}, 31)
    assert res["reply-quick"]["interval"] == [1, 1]
    assert res["reply-prior"]["changed"] == 0


@pytest.fixture
def full(tmp_path):
    source = WEB / "tactic016.pt"
    if not source.exists():
        pytest.skip("optional 016 weights")
    opts = {"committed": True, "material": WEB / "exchange037.json", "counter": 1}
    model = tmp_path / "old.pt"
    build(source, model, **opts)
    files = {
        "reply": WEB / "reply042.json",
        "quick": WEB / "quick042.json",
        "prior": WEB / "probe041.json",
    }
    shared = Shared(model, files)
    actors = {"old": load_actor(model)}
    for name, f in files.items():
        path = tmp_path / f"{name}.pt"
        build(source, path, **opts, probe=f, extend=True)
        actors[name] = load_actor(path)
    return shared, actors


def test_same_full_distributions_across_arms_colours_and_hidden_worlds(full):
    search, actors = full
    for key in ("clear", "direct", "press", "follow", "escape"):
        v = view(CASES[key], 0)
        assert view(CASES[key], 1) == v
        expected = {k: probabilities(a, v) for k, a in actors.items()}
        assert search.distributions(v) == expected
        if key in ("clear", "direct", "press"):
            for board in paired(v, 6 if key == "clear" else 9, holdout):
                assert (
                    search.distributions(Simulation(board, v.history).decision())
                    == expected
                )
    assert search.pick(view(CASES["direct"], 0)) == {
        "old": (49, 9),
        "reply": (33, 9),
        "quick": (49, 9),
        "prior": (33, 9),
    }
    assert search.pick(view(CASES["escape"], 0)) == {
        "old": (47, 52),
        "reply": (51, 53),
        "quick": (51, 53),
        "prior": (51, 53),
    }


def test_search_teacher_uses_the_right_side_and_follows_through(full):
    _, actors = full
    v = view(CASES["clear"], 1)
    for board in paired(v, 6, holdout):
        sim = Simulation(board, v.history)
        with pytest.raises(ValueError, match="opponent"):
            guide(actors["old"], sim, 6)
        sim.move((5, 11))
        trace = guide(actors["old"], sim, 6)
        assert trace[0]["search"] == (41, 46)
        assert trace[0]["fast"] != (41, 46)
        assert trace[1]["available"] and trace[1]["search_clear"]
        assert trace[1]["search"] == (54, 6)
        assert sim.history[-2][1:3] == (18, 13)
        assert sim.history[-1][1:3] == (54, 6)


def reply_case(key):
    from pathlib import Path

    case = json.loads(Path(__file__).with_name("reply_cases.json").read_text())[key]
    v = view(case, 0)
    assert v == view(case, 1)
    return v


def test_enemy_can_use_an_open_railway_in_both_good_and_bad_lines():
    from scripts.reply_risk import exits

    v = reply_case("exit")
    assert exits(v, 5, (15, 11)) == [30, 35, 40]
    for board in paired(v, 5, holdout):
        other = Simulation(board, v.history).decision()
        assert other == v
        assert exits(other, 5, (15, 11)) == [30, 35, 40]
    assert 35 in exits(reply_case("win"), 5, (15, 11))
    assert exits(view(CASES["clear"], 0), 6, (5, 11)) == []


def test_reaching_a_vacated_square_is_not_an_attack():
    from scripts.reply_labels import traces

    follow = {
        "search": [40, 5],
        "fast": [40, 5],
        "available": True,
        "fast_clear": True,
        "search_clear": True,
    }
    step = {"fast": [55, 50], "search": [54, 19]}
    row = {
        "move": [15, 5],
        "alt": [15, 11],
        "trace": [[], [step, follow], [], [dict(step, search=[55, 50]), follow]],
    }
    counts = traces([row])
    assert counts["left"] == 1 and counts["available"] == 2
    assert counts["still_available"] == counts["still_search_clear"] == 1


def test_three_turn_defence_is_independent_of_the_probe(tmp_path):
    from junqi.search.rescue import Defence
    from scripts.check_draws import choose
    from scripts.safe_replay import invariant

    v = reply_case("guard")
    d = Defence(v)
    assert d.check([(19, 24)], 2, True) == {(19, 24)}
    assert d.check([(19, 24)], 3, False) == {(19, 24)}
    assert d.check(v.actions, 3, True) == {(33, 30)}
    source = WEB / "tactic016.pt"
    if source.exists():
        for extend, m in ((False, (19, 24)), (True, (33, 30))):
            path = tmp_path / f"{extend}.pt"
            build(
                source,
                path,
                committed=True,
                material=WEB / "exchange037.json",
                counter=1,
                extend=extend,
            )
            actor = load_actor(path)
            assert choose(actor, v) == m
            assert invariant(actor, v, Random(717)) == probabilities(actor, v)
