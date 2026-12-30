"""Five actual pre-decision views. No truth labels or subsequent events."""

import json
from pathlib import Path

import pytest
import torch

from junqi.envs.game import reconstruct
from junqi.models.policy import load_actor
from junqi.search.contact_reply import FollowUp, refute
from scripts.contact_stats import grouped_interval
from scripts.recall_trial import verify

BASE = Path(__file__).parents[1] / "experiments" / "061.pt"


@pytest.mark.skipif(not BASE.exists(), reason="requires 061")
@pytest.mark.parametrize(
    ("key", "expected"),
    [
        ("40", FollowUp(9, (32, 31), False)),
        ("70", FollowUp(9, (34, 39), True)),
        ("9", None),
        ("15", None),
        ("328", FollowUp(8, (40, 41), True)),
    ],
)
def test_can_lose_two_pieces(key, expected):
    torch.set_num_threads(1)
    actor = load_actor(BASE)
    r = json.loads(Path(__file__).with_name("contact_cases.json").read_text())[key]
    v = reconstruct(r["own"], 0, r["events"][0][0], r["events"])
    m = tuple(r["old"])
    p = tuple(r["alternative"])

    def check(u, _):
        return refute(actor, u, m, p)

    assert check(v, None) == expected
    verify(v, None, expected, policy=check)
    with pytest.raises(ValueError, match="legal attacks"):
        refute(actor, v, p, m)


def test_paired_bootstrap_resamples_layouts_not_individual_contacts():
    # In each of two layouts the improvement and regression cancel exactly.
    assert grouped_interval([0, 0, 1, 1], [1, -1, 2, -2], 2) == [0.0, 0.0, 0.0]
    with pytest.raises(ValueError, match="layout"):
        grouped_interval([2], [1.0], 2)
