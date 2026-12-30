"""Regressions from synthetic crossed games. Fixtures contain no enemy setup."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from junqi.agents.inference import probabilities
from junqi.envs.game import reconstruct
from junqi.models.policy import load_actor
from junqi.search.evidence import Evidence
from junqi.search.flag_window import conditioned, survives, windows
from junqi.search.sampling import supported
from junqi.search.tree import Simulation
from scripts import window_trial as trial
from scripts.afterstate_pairs import load
from scripts.check_draws import choose
from scripts.duel_report import assess
from scripts.window_audit import audit, prove, worlds
from scripts.window_finish import FinishSearch, convert
from scripts.window_probe import probe

ROOT = Path(__file__).parents[1] / "experiments"


def case(key, name="window"):
    data = json.loads(Path(__file__).with_name(name + "_cases.json").read_text())[
        str(key)
    ]
    return reconstruct([0] * 30 + data["own"], 0, data["first"], data["events"])


def test_engineer_turn_cannot_be_combined_with_officer_strength():
    v = case(452)
    officer, engineer = (7, 8), (13, 8)
    assert v.board[7] == 6 and v.board[13] == 1
    assert windows(v, [officer, engineer]) == {officer: {3}, engineer: set()}
    assert convert(v, engineer) == convert(v, officer) == officer
    assert probe(v, engineer) == engineer
    assert assess(v, engineer)["known_opportunity"] == 1
    assert not assess(v, engineer)["known_taken"]
    assert assess(v, officer)["known_taken"] == 1
    for h, b in worlds(v, 889):
        assert h == 3 and prove(v, b, h, officer) > 0


@pytest.mark.parametrize(
    ("key", "old", "new", "flag", "allowed"),
    [
        (473, (5, 6), (5, 0), 1, False),
        (1, (9, 13), (9, 4), 3, True),
    ],
)
def test_conditional_is_never_treated_as_certain(key, old, new, flag, allowed):
    v = case(key)
    e = Evidence(v.history)
    start = supported(e)
    assert 12 in start[1] and 12 in start[3]
    subset = conditioned(e, flag)
    assert subset[flag] == {12} and 12 not in subset[4 - flag]
    assert supported(e) == start
    assert windows(v, [new])[new] == {flag}
    assert convert(v, old) == old
    assert probe(v, old) == (new if allowed else old)
    assert assess(v, new)["conditional_taken"] == 1
    alternatives = list(worlds(v, 1000 + key))
    assert [h for h, _ in alternatives] == [1, 3]
    for h, b in alternatives:
        u = Simulation(b, v.history).decision()
        assert v == u
        assert probe(u, old) == probe(v, old)
        if h == flag:
            assert prove(v, b, h, new) > 0


def test_adjacency_alone_is_not_a_certificate():
    v = case(189)
    assert windows(v, [(5, 6)]) == {(5, 6): set()}
    v = case(452)
    m = (7, 8)
    assert windows(replace(v, quiet=67), [m])[m] == {3}
    for q in (68, 69):
        assert not windows(replace(v, quiet=q), [m])[m]
    with pytest.raises(ValueError, match="quiet"):
        windows(v, [(7, 7)])
    b = list(v.board)
    b[b.index(-13)] = -9
    bad = replace(v, board=tuple(b))
    for fn in [windows, convert, probe]:
        with pytest.raises(ValueError, match="unmasked"):
            fn(bad, [m] if fn is windows else m)


def test_trade_bomb_and_counterattack_on_our_flag_refute_the_race():
    b = [0] * 60
    b[56] = 12
    b[6] = 6
    b[7] = -13
    assert survives(b, 6, {7: {1, 5}})
    for rank in (6, 9, 10):
        assert not survives(b, 6, {7: {1, rank}})
    b[51] = -13
    assert not survives(b, 6, {51: {1}, 7: {3}})


@pytest.mark.skipif(
    not (ROOT / "088.pt").is_file(), reason="needs local paired checkpoint"
)
@pytest.mark.parametrize(
    ("file", "key", "why"),
    [
        ("camp", 247, ("camp",)),
        ("paired", 362, ()),
        ("paired", 481, ()),
    ],
)
def test_089_preserves_camp_and_keeps_real_clearances(file, key, why):
    trial.setup(ROOT)
    v = case(key, file)
    old = choose(trial.actors["061"], v)
    choices, reasons, review = trial.decide(v, old)
    assert reasons == why and choices["088"] != old
    assert choices["089"] == (old if why else choices["088"])
    assert len(audit(v, choices, reasons, review)["flags"]) == 2


@pytest.mark.skipif(
    not (ROOT / "088.pt").is_file(), reason="needs local paired checkpoint"
)
def test_finish_search_replays_through_the_network_in_both_replacements():
    torch.set_num_threads(1)
    v = case(452)
    actor = load_actor(ROOT / "088.pt")
    actor.search = FinishSearch(load(ROOT / "088.pt"))
    expected = probabilities(actor, v)
    assert choose(actor, v) == (7, 8)
    for h, b in worlds(v, 752):
        s = Simulation(b, v.history)
        assert probabilities(actor, s.decision()) == expected
        s.move((7, 8))
        for reply in s.decision().actions:
            branch = Simulation(b, v.history)
            branch.move((7, 8))
            branch.move(reply)
            take = choose(actor, branch.decision())
            branch.move(take)
            assert branch.game.get_rewards()[0] == 1
