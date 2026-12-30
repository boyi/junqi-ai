import json
from dataclasses import replace
from pathlib import Path
from random import Random

import pytest
import torch

from junqi.agents.inference import neural_prior, probabilities
from junqi.envs.game import reconstruct
from junqi.models.clearance_value import NAMES
from junqi.models.paired_value import (
    SEEDS,
    VARIANTS,
    PairedValue,
    encode,
    mask,
    restore,
    tensors,
)
from junqi.models.policy import load_actor
from junqi.search.paired_plan import Assessment, interrupts
from junqi.search.paired_reply import COUNT, FEATURES, Pair, Route, compare
from junqi.web.service import Service
from scripts.challenge_routes import totals as human_totals
from scripts.challenge_routes import trials
from scripts.mine_flip import worlds
from scripts.safe_replay import invariant
from scripts.teach_probe import best

ROOT = Path(__file__).parents[1] / "experiments"


def position(key):
    data = json.loads(Path(__file__).with_name("paired_cases.json").read_text())[
        str(key)
    ]
    assert (
        set(data) == {"own", "first", "events"}
        and len(data["own"]) == 30
        and min(data["own"]) >= 0
    )
    return reconstruct([0] * 30 + data["own"], 0, data["first"], data["events"])


def route(d=10, **values):
    return Route(
        ((0, 3, 4, 0, -1, -1), (1, 5, d, 0, -1, -1)),
        tuple(float(values.get(k, 0)) for k in FEATURES),
    )


def test_require_loss_of_access_and_unanswered_attack_on_same_group():
    yes = Pair(route(win_contact=1), route(11))
    no = Pair(route(), route())
    assert interrupts((17, 11), [yes, yes, no, no])
    assert not interrupts((17, 11), [yes, no, no, no])
    for p in [
        Pair(yes.left, route(11, probe_possible=1)),
        Pair(route(win_contact=1, capture_in_reply=1), yes.right),
        Pair(yes.left, route(11, points=1, end=1)),
        Pair(yes.left, route(10)),
    ]:
        assert not interrupts((17, 11), [p] * COUNT)
    with pytest.raises(ValueError):
        interrupts((17, 11), [yes])


def test_paired_scorer_commutes_with_swap_and_sample_order():
    x = [0.0] * len(NAMES)
    pairs = [
        Pair(route(win_contact=i % 2), route(points=0.5 * i)) for i in range(COUNT)
    ]
    a, b = tensors([x], [encode(x, pairs)])
    model = PairedValue()
    for tag in VARIANTS:
        ref = model(a, mask(b, tag))
        torch.testing.assert_close(model(a, mask(b.flip(2), tag)), ref.flip(1))
        torch.testing.assert_close(model(a, mask(b.flip(1), tag)), ref)
    assert mask(b, "static")[..., 3:].count_nonzero() == 0
    assert mask(b, "one")[:, :, 0, 3:].count_nonzero() == 0
    assert torch.equal(mask(b, "one")[:, :, 1], b[:, :, 1])


def test_no_hypothetical_identity_or_trace_enters_model():
    x = [0.0] * len(NAMES)
    r = route(win_contact=1)
    q = replace(r, trace=())
    assert encode(x, [Pair(r, q)] * COUNT) == encode(x, [Pair(q, r)] * COUNT)
    with pytest.raises(ValueError):
        encode(x, [Pair(r, r)])
    with pytest.raises(ValueError):
        tensors([[float("inf")] * len(NAMES)], [encode(x, [Pair(r, r)] * COUNT)])
    with pytest.raises(ValueError):
        mask(torch.zeros(1), "misspelled")


def test_veto_and_policy_modes_are_distinct():
    class Parent:
        class proposal:
            selected = (32, 33)

        def action(self, _):
            return self.proposal.selected

    positive = ((0.25, 0.5),) * len(SEEDS)
    negative = ((0.75, 0.5),) * len(SEEDS)
    d = Assessment(
        Parent(),
        None,
        tuple([Pair(route(), route())] * COUNT),
        {"both": positive, "static": negative, "one": negative},
        True,
    )
    assert d.action("088B") == d.action("086") == d.action("087") == (32, 33)
    assert d.action("088") is d.action("088C") is d.action("088O") is None
    assert replace(d, interrupt=False).action("088") == (32, 33)
    assert replace(d, interrupt=False).action("088S") is None
    assert replace(d, pairs=(), interrupt=False).action() == (32, 33)
    with pytest.raises(ValueError):
        d.action("bad")


def test_reject_malformed_checkpoints():
    state = PairedValue().state_dict()
    models = {tag: [state] * len(SEEDS) for tag in VARIANTS}
    with pytest.raises(ValueError):
        restore({"both": [state]})
    with pytest.raises(ValueError):
        restore(dict(models, one=[state]))
    state["scale"][0] = 0.0
    with pytest.raises(ValueError):
        restore(models)


def test_unmasked_or_illegal_routes_rejected_before_sampling():
    v = position(362)
    b = list(v.board)
    b[6] = -9
    old, m = (17, 11), (32, 33)
    with pytest.raises(ValueError):
        compare(None, None, replace(v, board=tuple(b)), old, m, 6)
    for a, z, j in [(m, m, 6), (m, (1, 1), 6), (old, m, 53)]:
        with pytest.raises(ValueError):
            compare(None, None, v, a, z, j)


def models():
    if not (ROOT / "088.pt").is_file():
        pytest.skip("requires frozen paired scorer")
    torch.set_num_threads(1)
    return load_actor(ROOT / "088.pt"), load_actor(ROOT / "061.pt")


@pytest.mark.parametrize("key", [219, 247, 362, 481])
def test_historical_private_swap_reproduces_forecast_and_distribution(key):
    a, base = models()
    assert a.search.paired is None
    v = position(key)
    prior = neural_prior(a, v)
    old = best(v, probabilities(base, v))
    d = a.search.review(a, v, old, prior)
    assert len(d.pairs) == COUNT and d.parent
    assert all(
        e[5] == -1 for pair in d.pairs for r in (pair.left, pair.right) for e in r.trace
    )
    j = d.parent.proposal.target
    m = d.parent.proposal.selected
    assert compare(a.search, a, v, m, old, j) == tuple(
        Pair(p.right, p.left) for p in d.pairs
    )
    dist = probabilities(a, v)
    assert best(v, dist) == (d.action() or old)
    assert a.search.refine(a, v, prior, allow_rescue=False) == base.search.refine(
        base, v, neural_prior(base, v), allow_rescue=False
    )
    for _, u in worlds(v, j, 88502):
        assert u == v
        assert a.search.review(a, u, old, neural_prior(a, u)) == d
        assert probabilities(a, u) == dist


def test_retain_last_mobile_shuttle():
    a, base = models()
    v = position(106)
    assert best(v, probabilities(base, v)) == (13, 14)
    assert best(v, invariant(a, v, Random(881))) == (13, 17)


def test_requires_local_registration_and_per_match_consent(tmp_path, monkeypatch):
    models()
    monkeypatch.setenv("JUNQI_STUDY", str(tmp_path))
    folder = tmp_path / "TACTIC-088"
    folder.mkdir()
    (folder / "actor.pt").touch()
    (folder / "replay.jsonl").write_text('{"events":[]}\n')
    assert "TACTIC-088" not in Service(tmp_path).catalog()["models"]
    assert "TACTIC-088" not in trials(ROOT, include_087=True)
    current = trials(ROOT, include_088=True)
    service = Service(trials=current)
    assert service.catalog()["models"][-1] == "TACTIC-088"
    for opted in (False, True, False):
        token = service.handle(
            {"op": "new", "model": "TACTIC-088", "first": 0, "side": 1}
        )["token"]
        state = service.handle(
            {"op": "begin", "token": token, "volunteer": opted, "participant": "0" * 32}
        )
        assert "initial" not in state and "opening" not in state
        assert all(x >= 0 or x in (-12, -13) for x in state["cells"])
    row = list(human_totals(current))[-1]
    assert (row["started"], row["completed"]) == (1, 0)
    assert not service.catalog()["logs"]
