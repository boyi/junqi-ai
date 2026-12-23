"""Post-game labels may score blinded predictions, never change them."""

from collections import Counter
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from junqi._engine import relays
from junqi.models.policy import load_actor
from junqi.search.balanced import assignments
from junqi.search.evidence import Evidence, ORIGINS
from junqi.search.sampling import opening
from junqi.search.tree import Simulation
from junqi.web.service import BUNDLED
from scripts.confirm_candidate import prefix
from scripts.replay_balanced import predictions
from scripts.score_balanced import estimates, measure, summary
from scripts.trace_balanced import before_defence, trace
from scripts.verify_containment import load_pair


CASES = json.loads(Path(__file__).with_name("balanced_cases.json").read_text())


def test_calibration_changes_labels_only_after_sampling():
    torch.set_num_threads(1)
    model = load_actor(BUNDLED["TACTIC-012"])
    v = prefix(CASES["regression"])
    report = estimates(model.search, v)
    cells, moved, probs, moves, risks = report
    assert len(moves) >= 2 and cells and any(moved)
    assert probs.shape == (3, len(cells), 12)
    np.testing.assert_allclose(probs.sum(2), 1)
    assert risks.shape == (3, len(moves))
    assert np.all((risks >= 0) & (risks <= 1))
    e = Evidence(v.history)
    rows = model.search.distribution(e, v.history).tolist()
    results = {}
    for ranks in assignments(v, e, rows, tag="truth", count=64):
        start = opening(v)
        for t, r in zip(ORIGINS, ranks, strict=True):
            start[t] = -r
        sim = Simulation(start, v.history)
        truth = sim.game.get_global_state()[0]
        label = relays(truth, v.quiet, [(5, 6)])[0]
        if label in results:
            continue
        view = sim.decision()
        assert view == v
        other = estimates(model.search, replace(view, actions=view.actions[::-1]))
        assert other[:2] == report[:2] and other[3] == moves
        np.testing.assert_array_equal(other[2], probs)
        np.testing.assert_array_equal(other[4], risks)
        row = Counter(positions=1)
        measure(row, report, truth, v.quiet)
        assert row["positive"] + row["negative"] == len(moves)
        results[label] = row
    assert set(results) == {True, False}
    out = summary(list(results.values()), 2301)
    assert out["metrics"]["live"]["n"] == 2 * len(cells)
    assert out["metrics"]["raid"]["n"] == 2 * len(moves)


@pytest.mark.skipif("TACTIC-020" not in BUNDLED, reason="optional 020 weights")
def test_masked_switches_and_valuation_gate(tmp_path):
    p = torch.load(BUNDLED["TACTIC-020"], weights_only=True)
    base, candidate = tmp_path / "base.pt", tmp_path / "new.pt"
    torch.save(dict(p, relay=True), base)
    torch.save(dict(p, relay=True, balanced=True), candidate)
    new, old = load_pair(candidate, base, "balanced")
    root = before_defence(old)
    for name, case in CASES.items():
        v = prefix(case)
        assert v == prefix(case, 1)
        moves, alarms = predictions(new, old, v)
        assert moves == list(map(tuple, case["moves"]))
        assert alarms == case["alarms"]
        report = trace(root, old, new, v)
        assert report["moves"] == moves
        if name == "regression":
            a, b = (p["solo"] for p in report["passes"])
            assert a["accept"] and not b["accept"]
            assert b["check"] == [7, 0]
            assert [g > 0.015 for g in b["block_gains"]] == [False, True, False, True]
    torch.save(dict(p, relay=True, balanced=True, paired_margin=0.3), candidate)
    with pytest.raises(ValueError, match="different setting"):
        load_pair(candidate, base, "balanced")
