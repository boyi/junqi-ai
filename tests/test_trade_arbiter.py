"""The arbiter only sees its initial pieces, the public prefix and its own search."""

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from junqi import challenge119, challenge140
from junqi.challenge119 import reverse
from junqi.envs.game import reconstruct, rotate
from junqi.search import trade_arbiter as arb
from scripts import arbiter_eval as trial
from scripts import rank_mine

ROOT = Path(__file__).resolve().parents[1]
CASES = {
    "147": ((49, 19), (49, 24)),
    "150": ((54, 28), (54, 19)),
    "152": ((5, 7), (5, 6)),
}


def position(k):
    folder = ROOT / "tests"
    if k == "152":
        r = json.loads((folder / "trade_114.json").read_text())
    else:
        r = json.loads((folder / "arbiter_views.json").read_text())[k]
    return [0] * 30 + r["own"], r["first"], r["events"]


def sample(**kwargs):
    return replace(
        arb.Offer((5, 7), (5, 6), 2, (5, 6), (5, 7), (0.1,) * 8, (0.0,) * 8), **kwargs
    )


def test_initial_leader_cannot_decide_a_split_vote():
    a = sample(gains=(0.02, -0.04) * 4)
    b = replace(a, initial=a.hit)
    assert a.use("incumbent", 6) and not b.use("incumbent", 6)
    for s in (a, b):
        assert not s.use("twice", 6) and not s.use("consensus", 6)


def test_quorum_mean_raid_and_mobility_all_matter():
    a = sample(gains=(0.05,) * 6 + (-0.02,) * 2)
    assert a.use("consensus", 6)
    for bad in (
        replace(a, risks=(0.0,) * 7 + (0.125,)),
        replace(a, gains=(0.05,) * 5 + (-0.01,) * 3),
        replace(a, gains=(0.05,) * 7 + (-0.4,)),
        replace(a, movers=7),
    ):
        assert not bad.use("consensus", 6)
    assert replace(a, movers=7).use("consensus", 10)
    with pytest.raises(ValueError):
        a.use("always", 6)


@pytest.mark.parametrize("key", CASES)
def test_opportunity_from_public_information_in_both_seats(key):
    own, f, h = position(key)
    v = reconstruct(own, 0, f, h)
    assert reconstruct(own[::-1], 1, f ^ 1, list(map(reverse, h))) == v
    hit, wait = CASES[key]
    assert arb.opportunity(v, hit) and not arb.opportunity(v, wait)
    assert not arb.opportunity(replace(v, quiet=24), hit)
    with pytest.raises(ValueError, match="illegal"):
        arb.opportunity(v, (0, 0))
    b = list(v.board)
    b[hit[1]] = -5
    with pytest.raises(ValueError, match="unmasked"):
        arb.opportunity(replace(v, board=tuple(b)), hit)


@pytest.mark.parametrize(
    "condition",
    [
        "danger",
        "forced",
        "probe",
        "defence",
        "exposed",
        "win",
        "forced_win",
        "other",
        "missing",
    ],
)
def test_leave_mandatory_or_unverified_move_alone(condition, monkeypatch):
    own, f, h = position("152")
    v = reconstruct(own, 0, f, h)
    hit, wait = CASES["152"]
    d = [float(m == hit) for m in v.actions]
    d[v.actions.index(wait)] = 0.15
    g = SimpleNamespace(
        probes=condition == "probe",
        forced=condition == "forced",
        danger=condition == "danger",
        hangs=set(),
        allowed=set(v.actions),
        known={},
    )
    if condition not in ("forced", "danger"):
        monkeypatch.setattr(arb.advantage, "shortlist", lambda *args: (hit, wait))
    monkeypatch.setattr(arb.horizon, "permit", lambda *a: condition != "defence")
    monkeypatch.setattr(arb.attack, "prove", lambda *a: (0, condition == "forced_win"))
    monkeypatch.setattr(
        arb.blockade,
        "analyze",
        lambda *a: SimpleNamespace(
            can_win=condition == "win", can_lose=condition == "exposed"
        ),
    )

    def features(*args):
        if condition != "missing":
            pytest.fail("unexpected rollout")

    monkeypatch.setattr(arb.advantage, "features", features)
    after = [float(m == wait) for m in v.actions] if condition == "other" else d
    assert arb.compare(None, v, hit, None, None, None, g, d, d, after) is None


@pytest.mark.parametrize("seat", [0, 1])
def test_never_interrupt_or_repeat_plans(monkeypatch, seat):
    own, f, h = position("152")
    if seat:
        own, f, h = own[::-1], f ^ 1, list(map(reverse, h))
    post = arb.State()
    base = SimpleNamespace(
        actor=object(), step=lambda *args: (rotate((5, 7), seat), post)
    )
    p = arb.Player(base, [0] * 20)
    monkeypatch.setattr(p, "inspect", lambda *a: sample())
    m, s = p.step(own, seat, f, h)
    assert rotate(m, seat) == (5, 6) and s.changed

    def stop(*args):
        pytest.fail("re-entered review")

    monkeypatch.setattr(p, "inspect", stop)
    for prior in (
        s,
        arb.Pending(arb.State(early=True)),
        arb.Pending(arb.State(warned=True)),
    ):
        assert rotate(p.step(own, seat, f, h, prior)[0], seat) == (5, 7)
    post = arb.State(warned=True)
    assert p.step(own, seat, f, h) == (rotate((5, 7), seat), arb.Pending(post))


def test_group_only_identical_intervention_schedules():
    a = sample()
    b = sample(movers=8)
    assert trial.groups({3: a, 15: b}) == {
        (3,): ["incumbent", "twice", "consensus"],
        (3, 15): ["extended"],
    }


@pytest.mark.skipif(
    not all((ROOT / name).is_file() for name in challenge119.FILES),
    reason="frozen checkpoints",
)
@torch.no_grad()
def test_root_observation_is_local_and_does_not_change_a_move():
    torch.set_num_threads(1)
    base = challenge140.load()[1].player
    actor = base.actor
    # With only the loss cost, every nonzero reduction has a positive score.
    weights = [0.0] * 20
    weights[8] = -1
    p = arb.Player(base, weights)
    for k, (hit, wait) in CASES.items():
        own, f, h = position(k)
        v = reconstruct(own, 0, f, h)
        old = base.step(own, 0, f, h)
        assert old == (hit, arb.State())
        _, _, _, dist = rank_mine.context(actor, v)
        r = p.inspect(v, hit)
        assert (
            r.initial == arb.first(v, dist) == wait and r.hit == hit and r.wait == wait
        )
        assert r.ranked == hit
        assert len(r.gains) == 8 and min(r.gains) >= 0
        assert (
            p.inspect(reconstruct(own[::-1], 1, f ^ 1, list(map(reverse, h))), hit) == r
        )
        assert base.step(own, 0, f, h) == old
