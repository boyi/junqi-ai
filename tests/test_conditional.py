"""The rear check changes a decision only when the whole probability band agrees."""

import json
from dataclasses import replace
from math import hypot
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from junqi.search import conditional, rear
from junqi.search.conditional import DRAWS, Estimate, Stratum, armies, estimate, split
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard
from junqi.search.joint import LAYOUTS, MINES, SHIELD
from junqi.search.posterior import domains, layouts
from junqi.search.sampling import Sampler, opening
from junqi.search.tree import Search, Simulation
from scripts.conditional_pairs import jobs
from scripts.conditional_replay import changes
from scripts.formation_examples import label
from scripts.sampling_replay import observe

ROOT = Path(__file__).parents[1]
CASE = json.loads(Path(__file__).with_name("formation_cases.json").read_text())[2]
TACTICS = json.loads(Path(__file__).with_name("conditional_tactics.json").read_text())


def test_reweighting_does_not_reshuffle_armies_or_admit_a_contradiction():
    v = observe(CASE["view"])
    ev = Evidence(v.history)
    valid = list(layouts(domains(ev)))
    sampler = Sampler(ev, [[1 / 12] * 12 for _ in ev.options])
    q = torch.zeros(len(LAYOUTS), dtype=torch.float64)
    q[valid] = 1 / len(valid)
    p = q * (1 + 2 * SHIELD.double()) * (1 + MINES[:, 5].double())
    original = list(split(q, 5, 113))
    changed = list(split(p / p.sum(), 5, 113))
    assert len(original) >= 2
    assert any(g.mass != h.mass for g, h in zip(original, changed, strict=True))
    assert sorted(k for g in original for k in g.ids) == sorted(valid)
    for g, h in zip(original, changed, strict=True):
        boards = list(armies(sampler, opening(v), g))
        assert len(boards) == DRAWS
        assert boards == list(armies(sampler, opening(v), h))
        for b in boards:
            assert (b[5] == -11) == g.mine
            assert sorted(b[:30]) == sorted(-r for r in b[30:])
            assert label(b, 0) in g.ids
            assert Simulation(b, v.history).decision() == v


def groups():
    return [Stratum(False, 0.8, (0,), (0.8,), 0), Stratum(True, 0.2, (1,), (0.2,), 1)]


def test_pairs_weighted_by_mass_instead_of_number_of_draws():
    rows = [[(0, -0.03, -0.03)] * 2, [(0, 0.2, 0.2)] * 2]
    low, mid, high = [estimate(groups(), rows, x) for x in (0.5, 1, 2)]
    assert low.mine == pytest.approx(1 / 9)
    assert mid.short == pytest.approx(0.016)
    assert high.mine == pytest.approx(1 / 3)
    assert high.accept and mid.accept and not low.accept
    assert mid.error == 0
    # A certain mine or certain non-mine needs no absent stratum.
    assert estimate(groups()[1:], rows[1:], 0.5).mine == 1
    assert estimate(groups()[:1], rows[:1], 2).mine == 0


def test_paired_error_keeps_horizon_covariance_and_independent_strata():
    cancel = [(0, 0, 0.2), (0, 0.2, 0)]
    aligned = [(0, 0, 0), (0, 0.2, 0.2)]
    assert estimate(groups(), [cancel, cancel], 1).error == 0
    result = estimate(groups(), [aligned, aligned], 1)
    assert result.error == pytest.approx(hypot(0.08, 0.02))
    assert result.accept and not replace(result, error=0.101).accept
    assert not replace(result, risk=0.001).accept
    assert not replace(result, long=0).accept
    assert not replace(result, short=-0.001).accept


@pytest.mark.parametrize("failure", [0, 1, 2, None])
def test_even_a_low_prior_may_pass_but_no_failed_mixture_is_ignored(
    monkeypatch, failure
):
    v = observe(CASE["view"])
    ev = Evidence(v.history)
    guard = Guard(v, ev)
    first, second = map(tuple, CASE["moves"][:2])
    dist = [float(a == first) for a in v.actions]
    actor = SimpleNamespace(
        search=SimpleNamespace(conditional_rear=True, formation=None)
    )
    monkeypatch.setattr(rear, "distribution", lambda *_: 1 - MINES[:, 5].double())
    band = [Estimate(0, 0, 0.05, 0.04, 0.01) for _ in range(3)]
    if failure is not None:
        band[failure] = replace(band[failure], long=-0.01)
    monkeypatch.setattr(conditional, "compare", lambda *_, **kwargs: band)
    new = rear.reconsider(actor, v, ev, [], guard, dist, dist)
    assert v.actions[new.index(max(new))] == (second if failure is None else first)
    assert dist[v.actions.index(first)] == 1
    guard.forced = {first}
    assert rear.reconsider(actor, v, ev, [], guard, dist, dist) is dist
    guard.forced = set()
    tie = [1.0] * len(v.actions)
    assert rear.reconsider(actor, v, ev, [], guard, tie, dist) is tie


def test_054_switch_is_separate_from_forcing_attacks():
    payload = torch.load(
        ROOT / "junqi/web/tactic010.pt", weights_only=True, map_location="cpu"
    )
    for value in (1, True, None):
        with pytest.raises(ValueError, match="requires 053"):
            Search(dict(payload, conditional054=value))
    with pytest.raises(ValueError, match="require forcing"):
        Search(dict(payload, conditional=True))
    if (ROOT / "experiments/054.pt").exists():
        from junqi.models.policy import load_actor

        s = load_actor(ROOT / "experiments/054.pt").search
        assert s.conditional_rear and not s.conditional


def test_distinct_blocks_and_no_partial_pairs():
    schedule = list(jobs(Path("holdout"), 731601, 4))
    assert len(schedule) == len({i + s for i, _, s, *_ in schedule}) == 16
    with pytest.raises(ValueError, match="complete swap"):
        list(changes([]))


def test_archive_disagreements_on_masked_prefixes():
    from random import Random

    from junqi.models.policy import load_actor
    from junqi.search.habits import Habit
    from scripts.conditional_probe import probe
    from scripts.safe_replay import invariant
    from scripts.teach_probe import best

    paths = [ROOT / "experiments" / (v + ".pt") for v in ("051", "053", "054")]
    if not all(p.exists() for p in paths):
        pytest.skip("optional model weights")
    torch.set_num_threads(1)
    base, old, new = map(load_actor, paths)
    cases = json.loads(Path(__file__).with_name("conditional_cases.json").read_text())
    for i, case in enumerate(cases):
        v = observe(case["v"])
        test = probe(base, new, v, Habit(), 1)
        assert test is not None
        trial = test["trials"][0]
        for model, key, move in zip(
            (old, new), ("053", "054"), case["moves"], strict=True
        ):
            assert best(v, invariant(model, v, Random(i))) == tuple(move)
            assert test["actions"][trial[key]] == tuple(move)
        if i == 0:
            assert test["band"][0]["short"] < 0 < test["band"][2]["short"]
        elif i == 1:
            assert test["band"][1]["mine"] < 0.4 and trial["054"]
        elif i == 2:
            assert trial["053"] and not trial["054"]
        else:
            assert not trial["053"] and trial["054"]


@pytest.mark.parametrize(
    ("failure", "expected"), [(0, [0]), (1, [0, 1]), (2, [0, 1, 2]), (None, [0, 1, 2])]
)
def test_three_batch_confirmation_short_circuits_on_disagreement(
    monkeypatch, failure, expected
):
    v = observe(CASE["view"])
    ev = Evidence(v.history)
    guard = Guard(v, ev)
    first, other = map(tuple, CASE["moves"][:2])
    dist = [float(m == first) for m in v.actions]
    actor = SimpleNamespace(
        search=SimpleNamespace(formation=None, conditional_rear=True, confirm_rear=True)
    )
    monkeypatch.setattr(rear, "distribution", lambda *_: MINES[:, 5].double().clone())
    seen = []

    def evaluate(*args, replica):
        seen.append(replica)
        assert args[-1] == (first, other)
        return [Estimate(0.5, 0, 0.05, -0.1 if replica == failure else 0.04, 0.01)] * 3

    monkeypatch.setattr(conditional, "compare", evaluate)
    result = rear.reconsider(actor, v, ev, [], guard, dist, dist)
    assert seen == expected
    assert v.actions[result.index(max(result))] == (other if failure is None else first)


def test_confirmation_must_be_explicit():
    payload = torch.load(
        ROOT / "junqi/web/tactic010.pt", weights_only=True, map_location="cpu"
    )
    for invalid in (True, 1, None):
        with pytest.raises(ValueError, match="requires 054"):
            Search(dict(payload, confirm_rear054=invalid))


def test_sacrificing_an_officer_to_open_the_engineers_file():
    from junqi.audit_tactics import inspect_deep
    from junqi.search.attack import prove

    row = TACTICS["sacrifice"]
    v = observe(row["view"])
    m = tuple(row["move"])
    g = Guard(v, Evidence(v.history))
    assert v.board[m[0]] == 4 and g.known[m[1]] == {11}
    assert inspect_deep(v, m)["losing_attack"] == 1
    assert len(v.actions) == 61
    assert prove(v, g.known) == (4, [m])


def test_flag_alarm_already_lost_against_forcing_play():
    from junqi.audit_tactics import inspect_deep
    from junqi.search.rescue import Defence

    row = TACTICS["flag"]
    v = observe(row["view"])
    m = tuple(row["move"])
    assert inspect_deep(v, m)["avoidable_flag_in_two"] == 1
    proof = Defence(v)
    assert len(v.actions) == 32
    assert proof.check(v.actions, 1, True) == {(40, 36), (40, 46)}
    assert proof.check(v.actions, 2, False) == set(v.actions)


@pytest.mark.parametrize("version", ["053", "054", "054C"])
def test_critical_replies_across_rear_versions(version):
    from random import Random

    from junqi.models.policy import load_actor
    from scripts.safe_replay import invariant
    from scripts.teach_probe import best

    path = ROOT / "experiments" / (version + ".pt")
    if not path.exists():
        pytest.skip("optional rear checkpoint")
    torch.set_num_threads(1)
    actor = load_actor(path)
    for row in TACTICS.values():
        v = observe(row["view"])
        assert best(v, invariant(actor, v, Random(77831))) == tuple(row["move"])
