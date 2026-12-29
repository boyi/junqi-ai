import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from junqi.agents.inference import neural_prior
from junqi.envs.game import reconstruct
from junqi.models.mine_calibration import WIDTH, features, risk
from junqi.models.policy import load_actor
from junqi.models.shield import Shield
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard
from junqi.search.mine_choice import MineSearch, read_config
from junqi.search.mine_risk import (
    alternative,
    engineers,
    estimates,
    potential,
    uncertain,
)
from scripts.afterstate_pairs import load
from scripts.check_draws import choose
from scripts.fit_mine import solve
from scripts.mine_flip import verify, worlds

ROOT = Path(__file__).parents[1]
OLD = (49, 9)
ALT = (33, 9)


def view():
    row = json.loads(Path(__file__).with_name("mine_case.json").read_text())
    assert set(row) == {"own", "events", "first"}
    return reconstruct([0] * 30 + row["own"], 0, row["first"], row["events"])


def test_flip_unseen_defender_without_changing_the_player_view():
    v = view()
    (a, left), (b, right) = worlds(v, 9, 811)
    assert a[9] == -11 and b[9] != -11 and a[30:] == b[30:]
    assert left == right == v
    assert v.board[9] == -13 and v.board[49] == 8 and v.board[33] == 1
    assert potential(v, OLD) and not potential(v, ALT)
    assert ALT in engineers(v, 9)
    assert ALT not in engineers(v, 8)


@pytest.mark.parametrize(
    ("ranks", "ok"),
    [({11}, False), ({11, 12, 1}, False), ({2, 3}, False), ({11, 10}, True)],
)
def test_do_not_treat_known_mine_or_possible_flag_as_ordinary_risk(ranks, ok):
    assert uncertain(SimpleNamespace(known={9: ranks}), 9) == ok


def test_skip_when_forced_or_under_threat():
    v = view()
    g = Guard(v, Evidence(v.history, stable_sampling=True))
    actor = load_actor(ROOT / "junqi/web/informed.pt")
    assert alternative(actor, v, OLD, g) == ALT
    g.danger = {9}
    assert alternative(actor, v, OLD, g) is None
    g.danger = set()
    g.forced = {OLD}
    assert alternative(actor, v, OLD, g) is None
    g.forced = set()
    g.losses.add(ALT)
    assert alternative(actor, v, OLD, g) is None


def test_calibration_is_mirror_symmetric_and_finite_at_extremes():
    for i in range(10):
        assert features((0.0, 1.0), i, 70) == features(
            (0.0, 1.0), i // 5 * 5 + 4 - i % 5, 70
        )
    assert risk([0.0] * WIDTH, (0.0, 1.0), 3, 12) == 0.5
    with pytest.raises(ValueError):
        features((0.5, float("nan")), 3, 12)
    with pytest.raises(ValueError):
        features((0.5, 0.2), 10, 12)


def test_ridge_does_not_penalize_mean_log_odds():
    x = np.zeros((4, WIDTH))
    x[:, 0] = 1
    w = solve(x, np.array([0.0, 0.0, 1.0, 0.0]), 1.0)
    assert risk(w, (0.7, 0.1), 3, 20) == pytest.approx(0.25)


def test_checkpoint_is_strict():
    good = {
        "weights": [0.0] * WIDTH,
        "threshold": 0.30,
        "shield": Shield().state_dict(),
    }
    net, w, t = read_config(good)
    assert not net.training and w == (0.0,) * WIDTH and t == 0.3
    assert read_config(dict(good, weights=None))[1] is None
    for bad in (
        {"weights": [False] * WIDTH},
        {"weights": [float("inf")] * WIDTH},
        {"weights": [0.0]},
        {"shield": {}},
        {"threshold": True},
        {"threshold": 0.0},
        {"extra": 1},
    ):
        with pytest.raises(ValueError):
            read_config({**good, **bad})
    with pytest.raises(ValueError, match="061 parent"):
        MineSearch({"mine_risk081": good})


def test_frozen_models_act_the_same_with_or_without_the_mine():
    folder = ROOT / "experiments"
    if not (folder / "081.pt").exists():
        pytest.skip("requires frozen 081")
    torch.set_num_threads(1)
    v = view()
    for name, m in [("061", OLD), ("081J", OLD), ("081", ALT)]:
        a = load_actor(folder / (name + ".pt"))
        verify(a, v, m, 811)
    ev = Evidence(v.history, stable_sampling=True)
    prob = estimates(a.search, a.search.mine_net, v, ev, Guard(v, ev))[9]
    assert prob == pytest.approx((0.255562, 0.298881), abs=1e-5)
    assert risk(a.search.mine_weights, prob, 9, len(v.history)) == pytest.approx(
        0.373864, abs=1e-5
    )
    a.search.mine_threshold = 0.38
    assert choose(a, v) == OLD
    a.search.mine_threshold = 0.30
    base = load_actor(folder / "061.pt")
    prior = neural_prior(base, v)
    assert a.search.refine(a, v, prior, allow_rescue=False) == base.search.refine(
        base, v, prior, allow_rescue=False
    )
    with pytest.raises(ValueError, match="061 parent"):
        MineSearch(dict(load(folder / "081.pt"), preference080=None))
