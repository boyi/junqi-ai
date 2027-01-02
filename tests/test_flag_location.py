"""Machine prefixes only. Neither the label nor the opposing army is a policy input."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from junqi._engine import moves

from junqi import challenge119, challenge184
from junqi.envs.game import reconstruct, rotate
from junqi.models import flag_cover
from junqi.search import advance140
from junqi.search import before_probe as plan
from junqi.search.flag_window import survives
from scripts import flag_location_check as ck
from scripts import flag_location_fit as fit
from scripts import flag_location_mixture as mix
from scripts import route_variants
from scripts.branch_audit import unchanged

ROOT = Path(__file__).resolve().parents[1]
CASES = json.loads(Path(__file__).with_name("flag_location_cases.json").read_text())
FROZEN = pytest.mark.skipif(
    not all((ROOT / f).exists() for f in challenge119.FILES),
    reason="needs frozen weights",
)


def view(case):
    assert not any(case["own"][:30])
    return reconstruct(case["own"], 0, case["first"], case["history"])


def test_asymmetry_requires_public_evidence():
    model = ck.trial.load()
    assert model.left([0] * len(model.weights)) == 0.5
    x = [1, *([0] * (len(model.weights) - 1))]
    assert model.left(x) + model.left([-s for s in x]) == pytest.approx(1)
    with pytest.raises(ValueError):
        model.left(x[:-1])


def test_no_training_on_test_groups():
    for fn in [fit.train, mix.train]:
        with pytest.raises(ValueError):
            fn([{"key": [g, 1, 0]} for g in fit.data.TRAIN + ("181",)])


def test_no_ring_contributes_when_it_is_impossible():
    model = {"other": [0], "gate": [5000000], "ring": [0]}
    assert flag_cover.probability(model, [1], [False, False], [1]) == 0.5
    assert flag_cover.probability(model, [1], [True, False], [1]) > 0.999
    assert flag_cover.probability(model, [1], [False, True], [1]) < 0.001


def test_contact_cannot_unblock_a_counterattack():
    b = [0] * 60
    b[1], b[6], b[7], b[9], b[12], b[56] = -13, 8, 4, -13, -13, 12
    ranks = {1: {12}, 9: {9}, 12: {2}}
    v = SimpleNamespace(board=b, actions=moves(b, 0))
    old, other = (6, 1), (7, 12)
    assert old in v.actions and other in v.actions and survives(b, 6, ranks)
    assert not plan.retained(v, ranks, old, other)
    assert plan.retained(v, {**ranks, 9: {2}}, old, other)


@pytest.mark.parametrize("case", CASES)
def test_every_reply_in_both_flag_worlds(case):
    v = view(case)
    new, old = tuple(case["new"]), tuple(case["old"])
    assert new in plan.alternatives(v, old)
    result = ck.audit(
        v,
        case["first"],
        case["history"],
        plan.Pending(v, new, old),
        route_variants.draws(v, 3, 18612),
    )
    assert result["pairs"] == 3 and result["wins"] > 0 and result["retained"] > 0
    with pytest.raises(ValueError, match="stale"):
        plan.Pending(v, new, old).follow(v)


def test_marshal_cannot_be_risked_against_possible_mine():
    c = CASES[0]
    assert c["key"] == ["172", 16, 1]
    v = view(c)
    move = tuple(c["new"])
    assert v.board[move[0]] == 9 and not plan.protect(v, move)


def test_respect_commitments():
    p = advance140.State(early=True)
    empty = advance140.State()
    for before, post in ((p, empty), (empty, p)):
        fake = SimpleNamespace(actor=None, step=lambda *_, post=post: ((0, 1), post))
        assert plan.Player(fake, None).step([], 0, 0, [], before) == ((0, 1), post)


def test_reject_a_failed_probe_that_left_two_face_down_pieces():
    v = SimpleNamespace(
        board=[9, -13, 0, -13], actions=[(0, 1)], history=[(0, 4, 3, 2, 5, -1, -1)]
    )
    assert plan.propose(None, None, v, (0, 1)) is None


@FROZEN
def test_frozen_choices_do_not_change_on_swapped_flags():
    torch.set_num_threads(1)
    base = challenge184.load()[1].player
    model = ck.trial.load()
    wide = plan.Player(base, model, wide=True)
    strict = plan.Player(base, model)
    for case in CASES:
        v = view(case)
        b = next(route_variants.draws(v, 1, 18613))
        old, new = tuple(case["old"]), tuple(case["new"])
        choice = new if plan.protect(v, new) else old
        for army in (b, ck.swap(b)):
            for args in unchanged(v, army, case["first"], case["history"]):
                side = args[1]
                assert rotate(base.step(*args)[0], side) == old
                m, pending = wide.step(*args)
                assert (rotate(m, side), pending) == (new, plan.Pending(v, new, old))
                assert rotate(strict.step(*args)[0], side) == choice


def test_audit_rejects_inconsistent_labels():
    key = ["sample", 1, 0]
    g = {"group": "sample", "game": 1, "side": 0, "board": [0, -12], "first": 0}
    with pytest.raises(ValueError, match="without an intervention"):
        ck.check(g, {"key": key, "base": 1, "score": 0}, None)
    for ply, hit in ((1, True), (0, False)):
        row = {
            "key": key,
            "prefix": [],
            "ply": ply,
            "hit": hit,
            "old": [0, 1],
            "new": [4, 5],
        }
        with pytest.raises(ValueError, match="inconsistent probe"):
            ck.check(g, row, None)
