import json
from dataclasses import replace
from pathlib import Path
from random import Random

import pytest
import torch

from junqi.agents.inference import neural_prior
from junqi.envs.game import reconstruct
from junqi.models.policy import load_actor
from junqi.search.rescue import Defence
from scripts.afterstate_pairs import load
from scripts.matched_cycle import Cycle, cycle
from scripts.matched_shelter import Shelter, shelter
from scripts.safe_replay import invariant
from scripts.teach_probe import best


def endgame(file="matched_shelter.json"):
    data = json.loads(Path(__file__).with_name(file).read_text())
    assert set(data) == {"own", "first", "events"}
    assert len(data["own"]) == 30 and min(data["own"]) >= 0
    return reconstruct([0] * 30 + data["own"], 0, data["first"], data["events"])


def test_shuttle_exit_has_one_certified_camp():
    v = endgame()
    assert v.quiet == 62
    assert Defence(v).check(v.actions, 1, True) == {(11, 17)}
    assert shelter(v, (11, 5)) == (11, 17)


def test_keeps_attack_camp_and_immediate_draw():
    v = endgame()
    assert (11, 6) in v.actions and v.board[6] < 0
    for m in [(11, 6), (11, 17)]:
        assert shelter(v, m) == m
    for quiet in [47, 69]:
        assert shelter(replace(v, quiet=quiet), (11, 5)) == (11, 5)


def test_isolated_actor_changes_only_the_exposed_exit():
    path = Path(__file__).parents[1] / "experiments/086.pt"
    if not path.is_file():
        pytest.skip("local experiment weights required")
    torch.set_num_threads(1)
    v = endgame()
    agent = load_actor(path)
    assert best(v, invariant(agent, v, Random(281))) == (11, 5)
    agent.search = Shelter(load(path))
    assert best(v, invariant(agent, v, Random(281))) == (11, 17)

    agent.search = Cycle(load(path))
    assert best(v, invariant(agent, v, Random(281))) == (11, 17)
    prior = neural_prior(agent, v)
    frozen = agent.search.refine(agent, v, prior, allow_rescue=False)
    assert best(v, frozen) == (11, 5)


def test_cycle_does_not_start_a_new_loop_when_exit_drew():
    v = endgame("matched_exit.json")
    assert shelter(v, (36, 35)) == (36, 42)
    assert cycle(v, (36, 35)) == (36, 35)
    assert cycle(endgame(), (11, 5)) == (11, 17)
