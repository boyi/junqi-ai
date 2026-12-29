import json
from pathlib import Path

import pytest

from junqi.agents.inference import neural_prior, probabilities
from junqi.envs.game import reconstruct
from junqi.models.access_return import WIDTH
from scripts.mine_flip import worlds
from scripts.route_trial import eligible, players


def test_quiet_objective_is_separate_from_collision_forecast():
    z = [0.0] * WIDTH
    z[0] = 1.0
    z[3] = 0.5
    w = [1.0] + [0.0] * (WIDTH - 1)
    assert eligible(w, z)
    assert not eligible([-v for v in w], z)
    z[1] = 1.0
    assert not eligible(w, z)
    z[1] = 0.0
    z[3] = 0.499
    assert not eligible(w, z)


def test_route_rejects_direct_probe_and_respects_frozen_search():
    root = Path(__file__).parents[1] / "experiments"
    if not (root / "082.pt").exists():
        pytest.skip("requires frozen 082")
    a, q = players(root)
    row = json.loads(Path(__file__).with_name("access_cases.json").read_text())[
        "direct"
    ]
    v = reconstruct([0] * 30 + row["own"], 0, row["first"], row["events"])
    p = neural_prior(a, v)
    assert q.search.refine(q, v, p, allow_rescue=False) == a.search.refine(
        a, v, p, allow_rescue=False
    )
    assert q.search.proposal(v, (45, 5), p) is None
    ref = probabilities(a, v)
    for _, u in worlds(v, 6, 82291):
        assert probabilities(q, u) == ref
