"""Audit 020 against a small, self-contained pair of synthetic checkpoints."""

import json
from pathlib import Path
from random import Random

import pytest
import torch

from junqi.envs.game import BOARD, RULES
from junqi.search.defences import DefenceNet
from junqi.search.evidence import Evidence
from junqi.search.paired import PairedValue
from junqi.search.sampling import Sampler, opening
from junqi.search.tree import Simulation
from junqi.training.defences import proposal
from junqi.web.service import BUNDLED
from scripts.confirm_candidate import prefix
from scripts.defence_effects import independent
from scripts.defence_resample import measure
from scripts.defence_trials import check
from scripts.defence_width import select
from scripts.verify_containment import defence_decision, divergence, load_pair


CASES = json.loads(Path(__file__).with_name("defence_cases.json").read_text())


@pytest.fixture(scope="module")
def actors(tmp_path_factory):
    d = tmp_path_factory.mktemp("defences")
    torch.set_num_threads(1)
    torch.manual_seed(2020)
    raw = torch.load(BUNDLED["TACTIC-010"], weights_only=True)
    raw.update(coverage=True, raid=True, contain=True, intercept=True)
    torch.save(raw, d / "original.pt")
    raw.update(confirm=True, paired=PairedValue().state_dict(), paired_margin=1)
    torch.save(raw, d / "base.pt")
    torch.save(dict(raw, defences=DefenceNet().state_dict()), d / "new.pt")
    return d, *load_pair(d / "new.pt", d / "base.pt", "defences")


def test_validate_comparison_and_reject_backbone_drift(actors):
    d, _, _ = actors
    load_pair(d / "new.pt", d / "original.pt", "combined")
    with pytest.raises(ValueError):
        load_pair(d / "base.pt", d / "base.pt", "defences")
    raw = torch.load(d / "base.pt", weights_only=True)
    torch.save(dict(raw, paired_margin=0.5), d / "altered.pt")
    with pytest.raises(ValueError, match="different setting"):
        load_pair(d / "new.pt", d / "altered.pt", "defences")


def test_recheck_pruned_action_before_inspecting_truth(actors):
    _, new, old = actors
    case = CASES["interpose"]
    v = prefix(case)
    report = defence_decision(new, old, v)
    assert report["accept"] and report["weight"] == 0
    assert report["moves"] == list(map(tuple, case["moves"]))
    fixture = dict(case, counts=report["counts"], check=report["check"])
    assert check(new, old, fixture) == report
    with pytest.raises(ValueError, match="unexpected defence"):
        check(new, old, dict(fixture, pruned=False))
    e = Evidence(v.history)
    rows = old.search.distribution(e, v.history).tolist()
    sampler = Sampler(e, rows)
    results = []
    for seed in [17, 20]:
        initial = opening(v)
        for t, rank in sampler.draw(Random(seed)).items():
            initial[t] = -rank
        records = []
        for seat, m in enumerate(reversed(report["moves"])):
            s = Simulation(initial, v.history)
            assert s.decision() == v
            s.move(m)
            events = [[p, i, j, result, a, b] for p, i, j, result, _, a, b in s.history]
            records.append(dict(
                first=v.history[0][0], initial=initial, players=["a", "b"][::1-2*seat],
                game=seat + 1, board=BOARD, rules=RULES, events=events,
            ))
        row = divergence(*records, new, old, "defences")
        assert row["moves"] == report["moves"]
        result = measure(new, records[0], dict(row, folder="example"))
        results.append(result)
        with pytest.raises(ValueError, match="reproduce"):
            measure(new, records[0], dict(row, folder="example", gain=1.5))
    assert results[0] == results[1]
    assert len(results[0]["draws"]) == 8
    assert independent(old, v, report["moves"], 1, 2) == independent(old, v, report["moves"], 1, 2)


def test_audit_rejects_unconfirmed_switch_and_compares_same_subset(actors):
    _, new, old = actors
    info = defence_decision(new, old, prefix(CASES["unconfirmed"]))
    assert not info["accept"] and info["check"][0] <= info["check"][1]
    v = prefix(CASES["interpose"])
    subset, x = proposal(old, v, Random(12))
    moves, features, value, ids = select(new, old, v, subset)
    torch.testing.assert_close(features[[moves.index(m) for m in subset]], torch.tensor(x))
    assert moves[ids[0]] in subset and value[ids[1]] >= value[ids[0]]
    assert [list(moves[i]) for i in ids[2:]] == CASES["interpose"]["moves"]
    with pytest.raises(ValueError, match="subset"):
        select(new, old, v, subset[:1] * 2)
