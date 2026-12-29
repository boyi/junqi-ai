import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from junqi.agents.inference import neural_prior, probabilities
from junqi.envs.game import reconstruct
from junqi.models.access import Forecast
from junqi.models.access_return import WIDTH, accept, features, networks
from junqi.models.policy import load_actor
from junqi.models.shield import Shield
from junqi.search.access import offers, protect, targets
from junqi.search.access_choice import replayed, select
from junqi.search.guard import after
from junqi.search.support import SupportSearch, comparison, unpack
from scripts.access_rows import outcome
from scripts.afterstate_pairs import load
from scripts.fit_support import ridge
from scripts.mine_access import reachable
from scripts.mine_flip import worlds
from scripts.teach_probe import best

CASES = [("direct", (45, 5), (33, 6), 6), ("quiet", (14, 9), (14, 13), 8)]
ROOT = Path(__file__).parents[1]


def view(kind):
    raw = json.loads(Path(__file__).with_name("access_cases.json").read_text())[kind]
    assert set(raw) == {"own", "first", "events"}
    return reconstruct([0] * 30 + raw["own"], 0, raw["first"], raw["events"])


@pytest.mark.parametrize(("kind", "old", "alt", "j"), CASES)
def test_support_plan_is_independent_of_hidden_target(kind, old, alt, j):
    v = view(kind)
    (b, u), (c, w) = worlds(v, j, 8268)
    assert u == w == v and b[j] == -11 and c[j] != -11
    assert j in targets(v, old)
    assert not reachable(after(list(v.board), *old), j)
    _, g, _cells, raw, safe = offers(v, old)
    assert alt in safe[j]
    if kind == "direct":
        assert v.board[alt[0]] == 1 and alt[1] == j
    else:
        assert reachable(after(list(v.board), *alt), j)
    g.danger = {j}
    assert not protect(v, old, raw, g)


def test_select_one_target_with_stable_tie_break():
    a, b, c = (33, 6), (33, 8), (45, 11)
    assert select({}, {}) is None
    assert select({8: b, 6: a, 5: c}, {a: 0.1, b: 0.1, c: 0.8}) == 6
    assert select({6: a, 8: b}, {a: 0.1, b: 0.2}) == 8


def test_do_not_repeat_a_recent_quiet_route():
    v = SimpleNamespace(
        board=[0] * 60, history=[(0, 9, 14, 0), (1, 28, 29, 0)], quiet=2
    )
    assert replayed(v, (14, 9))
    assert not replayed(v, (14, 13))
    v.quiet = 1
    assert not replayed(v, (14, 9))


def test_contact_label_requires_original_officer_and_unmoved_target():
    b = [0] * 60
    b[6] = -11
    move = (45, 5)
    r = {"initial": b, "events": [[0, *move, 0], [1, 17, 21, 0], [0, 5, 6, 2]]}
    assert outcome(r, 0, 0, move, 6) == (True, 1)
    for reply in ([1, 6, 1, 0], [1, 10, 5, 1], [1, 10, 5, 3]):
        assert outcome(
            dict(r, events=[r["events"][0], reply, *r["events"][2:]]), 0, 0, move, 6
        ) == (True, 0)
    r["events"][2] = [0, 33, 6, 1]
    assert outcome(r, 0, 0, move, 6) == (True, 0)


def test_rotated_defender_and_horizon():
    b = [0] * 60
    b[53] = 11
    move = (45, 5)
    r = {
        "initial": b,
        "events": [[1, 14, 54, 0]]
        + [[0, 18, 23, 0], [1, 21, 20, 0]] * 3
        + [[0, 18, 23, 0], [1, 54, 53, 2]],
    }
    assert outcome(r, 0, 1, move, 6) == (True, 4)
    r["events"][1:1] = [[0, 18, 23, 0], [1, 21, 20, 0]]
    assert outcome(r, 0, 1, move, 6) == (True, 0)


def test_predicted_gain_must_be_positive_with_sufficient_risk():
    p = [0.6, 0.2, 0.1, 0.1]
    z = features([0.1] * 24, p, False, 1, 0.15)
    plus = ridge([z, z], [0.5, 1.0])
    minus = ridge([z, z], [-0.5, -1.0])
    assert len(plus) == len(z) == WIDTH
    assert accept(None, p, z) and accept(plus, p, z)
    assert not accept([0.0] * WIDTH, p, z) and not accept(minus, p, z)
    assert not accept(plus, [0.61, 0.2, 0.1, 0.09], z)
    with pytest.raises(ValueError):
        ridge([z], [1.1])


def test_strict_support_checkpoint():
    torch.set_num_threads(1)
    state = Forecast().state_dict()
    shield = Shield().state_dict()
    config = {"shield": shield, "forecast": [state] * 5, "gain": None}
    assert unpack(config)[2] is None
    for w in (
        [False] * WIDTH,
        [float("nan")] * WIDTH,
        [10.1] * WIDTH,
        [],
        [0.0] * (WIDTH + 1),
    ):
        with pytest.raises(ValueError):
            unpack(dict(config, gain=w))
    with pytest.raises(ValueError):
        networks([state] * 4)
    with pytest.raises(ValueError):
        unpack(dict(config, extra=True))
    with pytest.raises(ValueError):
        SupportSearch({"support082": config})


@pytest.mark.parametrize(("kind", "old", "alt", "j"), CASES)
def test_frozen_support_policy(kind, old, alt, j):
    root = ROOT / "experiments"
    if not (root / "082F.pt").exists():
        pytest.skip("requires frozen 082F")
    torch.set_num_threads(1)
    v = view(kind)
    base = load_actor(root / "061.pt")
    a = load_actor(root / "082F.pt")
    s = a.search
    prior = neural_prior(base, v)
    assert best(v, probabilities(base, v)) == old
    assert s.refine(a, v, prior, allow_rescue=False) == base.search.refine(
        base, v, prior, allow_rescue=False
    )
    k, m, p, z = comparison(s.layout_net, s.forecasts, v, old, prior)
    assert k == j and m == alt and p[3] > 0.10
    original = probabilities(a, v)
    assert best(v, original) == alt
    for _, u in worlds(v, j, 8268):
        assert probabilities(a, u) == original
    if (root / "082.pt").exists():
        active = load_actor(root / "082.pt")
        paired = probabilities(active, v)
        assert best(v, paired) == (alt if accept(active.search.gain, p, z) else old)
        for _, u in worlds(v, j, 8268):
            assert probabilities(active, u) == paired
    s.gain = (-1.0,) + (0.0,) * (WIDTH - 1)
    assert probabilities(a, v) == probabilities(base, v)
    with pytest.raises(ValueError):
        SupportSearch(dict(load(root / "082F.pt"), mine_risk081=None))
