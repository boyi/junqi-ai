from dataclasses import replace
from pathlib import Path
from random import Random
from types import SimpleNamespace

import pytest
import torch

from junqi.agents.inference import neural_prior
from junqi.models.staging import LIMIT, TYPES, WIDTH, Contact, outcomes, targets
from junqi.search import staging
from junqi.search.evidence import ORIGINS
from junqi.search.rescue import Defence
from junqi.search.tree import Search
from junqi.training.storage import records
from scripts import staging_pairs
from scripts.fit_staging import category, objective
from scripts.pursuit_pairs import load
from scripts.safe_replay import invariant
from scripts.sampling_replay import observe
from scripts.staging_data import canonical, label
from scripts.teach_probe import best

MODELS = Path(__file__).parents[1] / "experiments"
POSITIONS = Path(__file__).with_name("staging_cases.jsonl")


def case(name):
    row = next(x for x in records(POSITIONS) if x["case"] == name)
    return (
        observe(row["view"]),
        tuple(row["original"]),
        tuple(row.get("alternative", ())),
    )


def test_visible_cases_contain_only_own_army_and_public_prefix():
    for row in records(POSITIONS):
        assert set(row["view"]) == {"own", "first", "events"}
        assert len(row["view"]["own"]) == 30
        v = observe(row["view"])
        assert tuple(row["original"]) in v.actions
        if "alternative" in row:
            assert tuple(row["alternative"]) in v.actions


def test_staging_and_withdrawal_have_distinct_decision_points():
    u, m, _ = case("advance")
    assert targets(u, m)
    assert not targets(
        replace(u, history=u.history * ((LIMIT // len(u.history)) + 1)), m
    )
    assert not staging.eligible("withdraw", u, m)
    v, x, escape = case("scatter")
    assert staging.eligible("withdraw", v, x)
    assert not targets(v, x)
    assert not targets(v, escape)


def test_token_labels_follow_relocating_target_in_both_orientations():
    v = SimpleNamespace(history=())
    b = [0] * 60
    b[25] = -1
    b[26] = -9
    move = (35, 30)
    # The leading action was a bomb move to 30. Track its trading partner
    # from the *pre-reply* token map rather than by destination at capture.
    replies = [[1, 25, 20, 0, -1, -1], [0, 30, 20, 3, -1, -1]]
    y = label(v, move, replies, b, 0)
    assert y == 1 + ORIGINS.index(25) * TYPES + 1
    other = [-rank for rank in reversed(b)]
    assert y == label(v, move, [[0, 34, 39, 0], [1, 29, 39, 3]], other, 1)
    enemy = label(v, move, [[1, 25, 30, 3]], b, 0)
    senior = label(v, move, [[1, 26, 30, 3]], b, 0)
    assert category(torch.tensor([0, enemy, y, senior])).tolist() == [0, 1, 2, 3]
    assert label(v, move, [[1, 25, 20, 0], [0, 30, 26, 0]], b, 0) == 0
    assert label(v, move, [[1, 25, 20, 0], [0, 30, 1, 4]], b, 0) == 0


def test_detonation_distribution_masks_dead_and_unreachable_tokens():
    x = torch.zeros(2, 25, WIDTH)
    x[:, 2:4, 0] = 1
    x[:, 3, 2] = 1
    model = Contact()
    z = model(x)
    p = z.softmax(1)
    assert not p[:, 1:9].any()
    assert not p[:, 9].any()
    assert (p[:, 13] > 0).all()
    assert torch.allclose(outcomes(z).sum(1), torch.ones(2))
    loss = objective(z, torch.tensor([13, 0]))
    loss.backward()
    assert all(torch.isfinite(w.grad).all() for w in model.parameters())


def test_gate_requires_low_rank_risk_and_advantage_over_senior_trade():
    assert staging.risk([0.5, 0.1, 0.11, 0.08, 0.21])
    assert not staging.risk([0.42, 0.15, 0.15, 0.25, 0.03])
    assert not staging.risk([0.62, 0.12, 0.07, 0.0, 0.19])
    assert staging.accept([[0.06, 0.08], [0.0, -0.02]])
    assert not staging.accept([[0.06, 0.08], [0.0, -0.05]])
    assert not staging.accept([[0.04, 0.1], [0.0, 0.2]])


def test_sample_failure_keeps_control(monkeypatch):
    v, m, _ = case("scatter")
    actor = SimpleNamespace(search=SimpleNamespace(staging=("withdraw", None)))
    scores = [float(a == m) for a in v.actions]

    def fail(*args, **kwargs):
        raise ArithmeticError

    monkeypatch.setattr(staging, "worlds", fail)
    assert staging.reconsider(actor, v, scores, scores) is scores


def test_mirror_and_swap_do_not_create_a_fresh_layout():
    b = list(range(60))
    mirror = [x for i in range(0, 60, 5) for x in b[i : i + 5][::-1]]
    assert canonical(b) == canonical(mirror) == canonical([-x for x in reversed(b)])


@pytest.fixture(scope="module")
def actors():
    path = MODELS / "models"
    if not (MODELS / "061.pt").exists() or not all(
        (path / (tag + ".pt")).exists() for tag in staging_pairs.VERSIONS.values()
    ):
        pytest.skip("requires the 070 experiment")
    staging_pairs.setup(MODELS / "061.pt", path)
    return staging_pairs.players


def test_config_requires_single_frozen_parent(actors):
    data = load(MODELS / "061.pt")
    with pytest.raises(ValueError, match="requires the 061"):
        Search(dict(data, staging070={"mode": "withdraw"}, threats069="defence"))
    with pytest.raises(ValueError, match="unknown bomb"):
        Search(dict(data, staging070={"mode": "other"}))
    with pytest.raises(ValueError, match="frozen rank"):
        Search(dict(data, staging070={"mode": "withdraw", "model": {}}))


def test_paired_search_can_reject_network_and_is_masked(actors):
    v, m, alternative = case("advance")
    prior = neural_prior(actors["base"], v)
    z = staging.report(actors["paired"], v, m, prior)
    assert z["moves"] == [m, alternative] and not z["use"]
    assert staging.risk(z["prob"]) and not staging.accept(z["values"])
    for k in actors:
        assert best(v, invariant(actors[k], v, Random(70127))) == (
            alternative if k == "risk" else m
        )


@pytest.mark.parametrize("name", ["scatter", "six", "web", "senior"])
def test_withdrawal_and_protection_of_senior_trades(actors, name):
    v, m, escape = case(name)
    for key in ("base", "withdraw"):
        actual = best(v, invariant(actors[key], v, Random(70116)))
        assert actual == (escape if key == "withdraw" and escape else m)


def test_flag_alert_is_too_late_but_visible_prefixes_have_defences():
    v, _, _ = case("flag")
    d = Defence(v)
    assert len(v.history) == 81
    assert d.check(v.actions, 2, False) == set(v.actions)
    previous, _ = d.past(1)
    assert previous.check(previous.v.actions, 3, False) == set(previous.v.actions)
    # No future replies or referee identities are available to the earlier proof.
    for back, count in [(10, 4), (11, 7)]:
        earlier, played = d.past(back)
        assert earlier.v.history == v.history[: -2 * back]
        held = earlier.check(earlier.v.actions, 3, True)
        assert len(held) == count and (11, 10) in held
        assert played not in held
        assert not earlier.check([played], 3, False)
