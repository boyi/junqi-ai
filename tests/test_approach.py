"""The same public record before, during and after the last chance to defend."""

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from junqi._engine import approach_losses, extended_defence

from junqi.envs.game import reconstruct
from junqi.search import approach
from junqi.search.evidence import ORIGINS
from junqi.search.recall import survey
from junqi.search.rescue import Defence
from scripts.recall_trial import verify


def view(t):
    record = json.loads(Path(__file__).with_name("flank_view.json").read_text())
    return reconstruct([0] * 30 + record["own"], 0, 0, record["events"][: t - 1])


def ranks(v, cell):
    masks = Defence(v).masks
    group = sum(1 << r for r in range(4, 8))
    assert masks[cell] & group == group
    masks[cell] = group
    return masks


def test_quiet_approach_exposes_the_old_filter():
    v = view(123)
    masks = ranks(v, 36)
    assert not extended_defence(v.board, masks, v.quiet, (46, 42), 4, False, 1_000_000)
    assert all(approach_losses(v.board, masks, v.quiet, v.actions, 4, 35000))
    assert not any(approach_losses(v.board, masks, v.quiet, v.actions, 4, 0))
    assert not approach_losses(
        v.board, Defence(v).masks, v.quiet, [(46, 42)], 4, 35000
    )[0]


def test_only_one_proven_defence_before_the_attacker_crosses():
    v = view(107)
    bad = approach_losses(v.board, ranks(v, 36), v.quiet, v.actions, 4, 35000)
    assert [a for a, b in zip(v.actions, bad, strict=True) if not b] == [(52, 54)]
    assert approach.held(v, Defence(v).masks, (52, 54), 4)
    u = view(109)
    assert all(approach_losses(u.board, ranks(u, 42), u.quiet, u.actions, 4, 35000))


def test_do_not_label_a_forced_position_as_one_bad_exchange():
    v = view(117)
    assert all(approach_losses(v.board, ranks(v, 48), v.quiet, v.actions, 4, 35000))
    assert not approach.rescue(None, view(119), (52, 51)).pending


def mock_policy(monkeypatch):
    monkeypatch.setattr(
        approach, "neural_prior", lambda actor, v: [1.0] * len(v.actions)
    )
    actor = SimpleNamespace(
        search=SimpleNamespace(distribution=lambda e, h: torch.ones(len(ORIGINS), 12))
    )
    return lambda v, state: approach.rescue(actor, v, (21, 17))


def test_rotations_and_substitutions_keep_the_same_cover(monkeypatch):
    policy = mock_policy(monkeypatch)
    v = view(107)
    q = policy(v, None)
    assert q.move == (52, 54) and q.threat == (4, 5, 6, 7)
    assert q.pending.remaining == 3
    verify(v, None, q, policy=policy)
    with pytest.raises(ValueError, match="stale"):
        approach.resume(None, view(109), (52, 46), q.pending)


def test_unknown_or_unconfirmed_risk_is_insufficient(monkeypatch):
    v = view(107)
    policy = mock_policy(monkeypatch)
    monkeypatch.setattr(approach, "LOSS_FUEL", 0)
    assert policy(v, None) == approach.Decision((21, 17))
    monkeypatch.setattr(approach, "LOSS_FUEL", 12000)
    monkeypatch.setattr(approach, "HOLD_FUEL", 0)
    assert policy(v, None) == approach.Decision((21, 17))


def test_continuation_after_actual_capture_and_redeployment(monkeypatch):
    monkeypatch.setattr(
        approach.intruder, "neural_prior", lambda actor, v: [1.0] * len(v.actions)
    )
    v = view(107)
    _, sim = survey(v, 36, [4])[0]
    q = mock_policy(monkeypatch)(v, None)
    for k, (attack, proposal) in enumerate(
        [((23, 19), (54, 9)), ((19, 9), (9, 6)), ((48, 53), (21, 17))]
    ):
        sim.move(q.move)
        sim.move(attack)
        u = sim.decision()
        assert proposal in u.actions
        masks = approach.project(q.pending, u)
        assert all(
            bool(mask) == (r < 0) for r, mask in zip(u.board, masks, strict=True)
        )
        q = approach.resume(None, u, proposal, q.pending)
        assert approach.held(u, masks, q.move, 3 - k)
    assert q.pending is None


def test_certain_loss_is_not_vetoed_by_an_estimate(monkeypatch):
    v = view(107)
    d = Defence(v)
    monkeypatch.setattr(approach, "approach_losses", lambda *args: [True])
    assert approach.supported(None, v, (21, 17), (52, 54), d)


def test_mask_projection_keeps_the_rank_of_the_survivor():
    v = view(107)
    masks = [0] * 60
    masks[35] = (1 << 2) | (1 << 7)
    masks[36] = (1 << 3) | (1 << 10) | (1 << 11)
    q = approach.Cover(v, (40, 35), tuple(masks), 2)
    # Our captain loses to the survivor. The other enemy leaves its station.
    u = replace(
        v, history=(*v.history, (0, 40, 35, 2, 3, -1, -1), (1, 36, 37, 0, 0, -1, -1))
    )
    actual = approach.project(q, u)
    assert (
        actual[35] == 1 << 7 and actual[36] == 0 and actual[37] == (1 << 3) | (1 << 10)
    )
    u = replace(u, history=(*u.history[:-1], (1, 36, 37, 1, 2, -1, -1)))
    assert approach.project(q, u)[37] == 1 << 3


def test_invalid_inputs_are_not_treated_as_search_failures():
    v = view(107)
    with pytest.raises(ValueError, match="unmasked"):
        approach.rescue(
            None,
            replace(v, board=tuple(-3 if x == -13 else x for x in v.board)),
            (21, 17),
        )
    with pytest.raises(ValueError, match="illegal"):
        approach.rescue(None, v, (21, 51))
    with pytest.raises(ValueError):
        approach_losses(v.board, Defence(v).masks, v.quiet, [(21, 51)], 4, 10)
    assert not approach.eligible(replace(v, quiet=63), (21, 17))


@pytest.mark.parametrize("veto", [0, 1, None])
def test_both_panels_must_support_an_uncertain_rescue(monkeypatch, veto):
    v = view(107)
    d = Defence(v)
    forecast = SimpleNamespace(distribution=lambda e, h: torch.ones(len(ORIGINS), 12))
    monkeypatch.setattr(approach, "posterior", lambda *args: args[-1])
    monkeypatch.setattr(
        approach.tempo,
        "compare",
        lambda *args: approach.tempo.Panel(
            -0.1
            if veto is not None and args[-1] == approach.tempo.SEEDS[veto]
            else 0.1,
            0,
            False,
        ),
    )
    assert approach.supported(
        SimpleNamespace(search=forecast), v, (21, 17), (52, 54), d
    ) == (veto is None)


def test_112b_first_intervention_is_reproducible_on_private_input():
    path = Path("experiments/061.pt")
    if not path.is_file():
        pytest.skip("requires frozen 061")
    record = json.loads(Path(__file__).with_name("flank_view.json").read_text())
    player = approach.ApproachPlayer(path, balanced=True)
    m, plan = player.step([0] * 30 + record["own"], 0, 0, record["events"][:102])
    assert m == (10, 30)
    assert plan.previous == view(103) and plan.deferred == (10, 20)
    assert plan.remaining == 3
    # After the opponent advances, the deferred move's original source
    # is empty. The defender must not blindly replay that proposal.
    following = record["events"][:102] + [
        [0, 10, 30, 0, -1, -1],
        [1, 27, 32, 0, -1, -1],
    ]
    n, q = player.step([0] * 30 + record["own"], 0, 0, following, plan)
    assert n == (30, 25) and q.remaining == 2 and q.deferred is None


@pytest.mark.parametrize(
    ("idx", "result"), [(0, "forced_if_threat"), (1, "forced"), (2, "holds_five")]
)
def test_horizon_attribution_uses_only_the_public_prefix(idx, result):
    from scripts.approach_credit import classify

    case = json.loads(Path(__file__).with_name("approach_views.json").read_text())[idx]
    assert set(case) == {"own", "events", "old", "move"}
    v = reconstruct([0] * 30 + case["own"], 0, case["events"][0][0], case["events"])
    report = classify(v, tuple(case["old"]), tuple(case["move"]))
    assert report["status"] == result
    if result == "forced":
        assert report["legal"] == report["public_losses"] == 9
        assert report["old_public"] == 4 and report["new_public"] == 5
    if result == "holds_five":
        assert report["old_public"] == 4 and report["new_conditional"] is None


def test_four_turn_hold_does_not_establish_survival_for_five():
    from scripts.approach_credit import classify

    v = view(103)
    stats = classify(v, (10, 20), (10, 30))
    assert stats["status"] == "unresolved"
    with pytest.raises(ValueError):
        classify(v, (10, 20), (10, 20))
