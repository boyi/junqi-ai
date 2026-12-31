"""A safe-looking alternative may still lose within two replies."""

import json
from pathlib import Path

import pytest

from junqi.audit_tactics import inspect_deep
from junqi.envs.game import reconstruct
from scripts.recall_trial import verify


@pytest.mark.parametrize(
    ("case", "verdict"),
    [
        ("93", "breach_all_moves_lose"),
        ("1", "breach_proven_escape"),
        ("legacy", "breach_unresolved"),
    ],
)
def test_warning_requires_a_separate_certificate(case, verdict):
    if case == "legacy":
        source = Path(__file__).with_name("safety_cases.json")
        z = json.loads(source.read_text())["avoidable_flag_in_two"]
        m = tuple(z["old"])
    else:
        source = Path(__file__).with_name("breach_views.json")
        z = json.loads(source.read_text())[case]
        m = tuple(z["move"])
    v = reconstruct([0] * 30 + z["own"], 0, z["events"][0][0], z["events"])
    report = inspect_deep(v, m)
    assert report["avoidable_flag_in_two"] == 1
    assert {k: n for k, n in report.items() if k.startswith("breach_")} == {verdict: 1}
    verify(v, m, report, policy=inspect_deep)
