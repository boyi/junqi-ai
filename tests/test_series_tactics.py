"""Four public counterexamples to treating a tactical warning as a proven mistake."""

import json
from pathlib import Path
from random import Random

import pytest
import torch

from junqi.audit_tactics import inspect, inspect_deep
from junqi.models.policy import load_actor
from junqi.search.habits import Habit
from junqi.search.rescue import Defence
from scripts.safe_replay import invariant
from scripts.sampling_replay import observe
from scripts.teach_probe import best

CASES = json.loads(Path(__file__).with_name("series_tactics.json").read_text())


@pytest.mark.parametrize(
    ("case", "warning"),
    [("bomb", "bomb_on_small_piece"), ("hang", "quiet_hanging_piece")],
)
def test_material_alarm_is_the_only_three_reply_defence(case, warning):
    row = CASES[case]
    v = observe(row["view"])
    m = tuple(row["move"])
    assert inspect_deep(v, m)[warning] == 1
    proof = Defence(v)
    assert proof.check(v.actions, 3, True) == {m}
    assert proof.check(v.actions, 3, False) == set(v.actions) - {m}


def test_shuttle_is_the_only_move_without_a_forced_loss():
    row = CASES["shuttle"]
    v = observe(row["view"])
    m = tuple(row["move"])
    assert inspect(v, m)["five_shuttle_moves"] == 1
    assert len(v.actions) == 11
    proof = Defence(v)
    assert proof.check(v.actions, 3, False) == set(v.actions) - {m}
    # No proof of loss is not a guarantee of a draw.
    assert not proof.check(v.actions, 3, True)


def test_local_exposure_warning_in_an_already_lost_position():
    row = CASES["flag"]
    v = observe(row["view"])
    m = tuple(row["move"])
    assert inspect_deep(v, m)["avoidable_flag_in_two"] == 1
    proof = Defence(v)
    assert proof.check(v.actions, 1, True) == {m}
    assert proof.check(v.actions, 3, False) == set(v.actions)


@pytest.mark.parametrize("version", ["053", "054", "054C"])
def test_final_policy_under_alternate_armies(version):
    path = Path(__file__).parents[1] / f"experiments/{version}.pt"
    if not path.exists():
        pytest.skip(f"optional {version} weights")
    torch.set_num_threads(1)
    model = load_actor(path)
    for row in CASES.values():
        model.search.habit = Habit(tuple(row["weights"]))
        v = observe(row["view"])
        assert best(v, invariant(model, v, Random(73736))) == tuple(row["move"])
