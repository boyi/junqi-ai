import json
from pathlib import Path
from random import Random
from types import SimpleNamespace

import pytest
import torch

from junqi.models import entry_replies as replies
from junqi.models.contrast import ContrastValue, rollout
from junqi.models.policy import load_actor
from junqi.search.tree import Search, Simulation
from scripts import fit_entry_replies as fit
from scripts import reply_traces
from scripts.entry_reply_pairs import build, setup
from scripts.pursuit_pairs import load
from scripts.safe_replay import invariant
from scripts.sampling_replay import observe

HERE = Path(__file__).parent
BASE = HERE.parent / "experiments/061.pt"


def engineers():
    return [
        json.loads(s)
        for s in (HERE / "contrast_engineers.jsonl").read_text().splitlines()
    ]


class Uniform:
    def __init__(self):
        self.search = SimpleNamespace(replies=self)

    def __call__(self, x):
        return torch.zeros_like(x.mask, dtype=torch.float32).masked_fill(
            ~x.mask, -torch.inf
        )


def test_moves_only_compete_with_real_alternatives_in_the_same_view():
    a, b = [observe(r["view"]) for r in engineers()]
    actor = Uniform()
    x, mask = replies.inputs(actor, [a, b])
    assert x.shape == (2, max(len(a.actions), len(b.actions)), replies.WIDTH)
    assert mask.sum(1).tolist() == [len(a.actions), len(b.actions)]
    net = replies.EntryReplies()
    scores = net(x, mask)
    assert torch.isfinite(scores[mask]).all()
    assert torch.isneginf(scores[~mask]).all()
    assert torch.allclose(
        net(*replies.inputs(actor, [a]))[0], scores[0, : len(a.actions)], atol=1e-6
    )
    # Unrelated positions and padded options must not affect pooling.
    changed = x.clone()
    changed[1] = 500
    changed[~mask] = -500
    assert torch.equal(net(changed, mask)[0], scores[0])
    p = torch.randperm(x.size(1))
    assert torch.allclose(net(x[:, p], mask[:, p]), scores[:, p], atol=1e-6)


def test_only_the_route_channels_are_disabled_for_the_local_control():
    v = observe(engineers()[0]["view"])
    x, legal = replies.inputs(Uniform(), [v])
    a = replies.EntryReplies(local=True)
    b = replies.EntryReplies()
    b.load_state_dict(a.state_dict())
    assert x[..., -replies.ROUTES :].abs().sum() > 0
    y = x.clone()
    y[..., -replies.ROUTES :] = 0
    assert torch.equal(a(x, legal), a(y, legal))
    assert torch.equal(b(y, legal), a(x, legal))


def test_features_ignore_the_referees_choice_of_compatible_hidden_army():
    r = json.loads((HERE / "arsenal_entrances.json").read_text())
    b = r["referee"] + r["view"]["own"]
    c = b.copy()
    c[0], c[6] = c[6], c[0]
    assert c != b
    v = observe(r["view"])
    sims = [Simulation(board, v.history) for board in (b, c)]
    assert all(s.decision() == v for s in sims)
    replies.advance(Uniform(), replies.EntryReplies(), sims)
    assert sims[0].prefix[0][1:3] == sims[1].prefix[0][1:3]


def test_fit_determinism_and_contact_loss():
    views = [observe(r["view"]) for r in engineers()]
    data = fit.batch(Uniform(), [(v, 0, 2, i) for i, v in enumerate(views)])
    for local in (True, False):
        kwargs = {"local": local, "epochs": 2}
        a, b = [fit.fit([data], [data], **kwargs) for _ in range(2)]
        assert all(torch.equal(a["state"][k], b["state"][k]) for k in a["state"])
        assert replies.restore(a).local is local
    scores = torch.tensor([[0.0, 0.0]])
    for labels in [torch.tensor([0]), torch.tensor([1])]:
        _, loss = fit.loss(scores, labels, torch.tensor([[True, False]]))
        assert loss.item() == 0.25


def test_invalid_weights_are_rejected():
    for bad in [None, {}, {"local": 1, "state": {}}, {"local": False, "state": {}}]:
        with pytest.raises(ValueError):
            replies.restore(bad)
    state = replies.EntryReplies().state_dict()
    state["head.2.bias"][0] = float("nan")
    with pytest.raises(ValueError):
        replies.restore({"local": True, "state": state})
    bare = load(HERE.parent / "junqi/web/tactic010.pt")
    with pytest.raises(ValueError, match="entry replies"):
        Search(dict(bare, entry_replies064={}))


def test_teacher_replay_uses_correct_side_and_rejects_tampering(monkeypatch):
    r = json.loads((HERE / "arsenal_entrances.json").read_text())
    v = observe(r["view"])
    b = r["referee"] + r["view"]["own"]
    masked = {
        "key": ["test", 0, 1],
        "view": r["view"],
        "moves": [list(m) for m in v.actions[:2]],
    }

    def pairs(*args):
        for _ in range(16):
            yield 0, b
        for _ in range(16):
            yield 1, b

    monkeypatch.setattr(reply_traces, "teacher", Uniform(), raising=False)
    monkeypatch.setattr(reply_traces, "worlds", pairs)
    monkeypatch.setattr(reply_traces, "choose", lambda a, v: v.actions[0])
    monkeypatch.setattr(
        reply_traces, "proposal", lambda *a: {"moves": v.actions[:2], "x": [0.1]}
    )
    monkeypatch.setattr(reply_traces, "bucket", lambda b: 4)
    monkeypatch.setattr(fit, "worlds", pairs)
    monkeypatch.setattr(fit, "bucket", lambda b: 4)
    row = reply_traces.trace((masked, 1, False))
    examples = list(fit.examples(Uniform(), row, False))
    assert {e[2] for e in examples} == {2, 3, 4} and all(e[1] == 0 for e in examples)
    with pytest.raises(ValueError, match="split"):
        list(fit.examples(Uniform(), row, True))
    with pytest.raises(ValueError, match="masked"):
        reply_traces.trace(({**masked, "secret": b}, 1, False))
    draw = row["draws"][0]
    draw["army"] = draw["army"].copy()
    draw["army"][0], draw["army"][6] = draw["army"][6], draw["army"][0]
    with pytest.raises(ValueError, match="sampled army"):
        list(fit.examples(Uniform(), row, False))
    draw["army"] = b[:30]
    draw["lines"][0] = draw["lines"][0][:1]
    with pytest.raises(ValueError, match="truncated"):
        list(fit.examples(Uniform(), row, False))


@pytest.mark.skipif(not BASE.exists(), reason="requires 061")
def test_rollouts_use_student_for_exactly_three_masked_plies(tmp_path, monkeypatch):
    base = load(BASE)
    prior = tmp_path / "prior.pt"
    torch.save(dict(base, contrast063=ContrastValue().state_dict()), prior)
    original = load_actor(prior)
    assert original.search.entry_replies is None
    paths = []
    for local in [False, True]:
        weights = tmp_path / "weights.pt"
        torch.save(
            {"local": local, "state": replies.EntryReplies().state_dict()}, weights
        )
        path = tmp_path / f"model-{local}.pt"
        build(prior, weights, path)
        paths.append(path)
    setup(BASE, prior, *paths, None)
    with pytest.raises(ValueError, match="designated"):
        setup(BASE, prior, *reversed(paths), None)
    actor = load_actor(paths[0])
    assert actor.search.relay == original.search.relay
    calls = []
    old = replies.advance

    def log(actor, student, sims):
        calls.append(max(len(s.prefix) for s in sims))
        old(actor, student, sims)

    monkeypatch.setattr(replies, "advance", log)
    case = engineers()[0]
    v = observe(case["view"])
    ms = list(map(tuple, case["moves"]))
    prev = rollout(original, v, ms)
    assert not calls
    result = rollout(actor, v, ms)
    assert calls == [1, 2, 3] and torch.isfinite(result).all()
    assert torch.equal(rollout(original, v, ms), prev)
    invariant(actor, v, Random(64011))


def test_same_file_rail_detour_from_a_masked_reply_view():
    from scripts.safe_replay import alternate

    case = next(row for row in engineers() if row["case"] == 29)
    v = observe(case["view"])
    b, view = next(alternate(v, Random(64029)))
    assert view == v
    sim = Simulation(b, v.history)
    sim.move(tuple(case["moves"][1]))
    reply = sim.decision()
    assert reply.history[-1][:4] == (1, 27, 52, 0)
    assert len(replies.possibilities(reply.history)[52]) > 1
    assert replies.constrained(reply.history)[52] == [1]
    frozen, legal = replies.inputs(Uniform(), [reply])
    new, mask = replies.inputs(Uniform(), [reply], exact=True)
    assert torch.equal(legal, mask)
    assert not torch.equal(new, frozen)
    assert torch.equal(replies.inputs(Uniform(), [reply])[0], frozen)


@pytest.mark.parametrize(
    "gain,last,use",
    [(0.1, 0.04, False), (0.1, 0.041, True), (0.1, -0.1, False), (0.01, 0.2, False)],
)
def test_unweighted_last_horizon_must_also_support_switch(monkeypatch, gain, last, use):
    from junqi.search import contrast

    ms = [(32, 8), (32, 7)]
    monkeypatch.setattr(contrast, "proposal", lambda *args: {"x": [0.4], "moves": ms})
    x = torch.zeros(32, 16, dtype=torch.double)
    x[:, -3] = 1
    x[:16, -1] = last * 2
    monkeypatch.setattr(contrast, "rollout", lambda *args: x)
    search = SimpleNamespace(
        contrast=lambda _: (torch.tensor([gain]), torch.zeros(1, 2, 4)),
        entry_leaf_check=True,
        confirm_contrast=False,
    )
    actor = SimpleNamespace(search=search)
    q = contrast.evaluate(actor, None, ms[0])
    assert q["use"] is use
    assert q["checks"] == pytest.approx([last] if gain > 0.04 else [])
    search.entry_leaf_check = False
    assert contrast.evaluate(actor, None, ms[0])["use"] is (gain > 0.04)


@pytest.mark.skipif(not BASE.exists(), reason="requires 061")
def test_evidence_modes_only_accept_the_matching_sibling(tmp_path):
    from scripts import entry_evidence_pairs as evidence

    parent = load(BASE)
    parent["contrast063"] = ContrastValue().state_dict()
    student = {"local": False, "state": replies.EntryReplies().state_dict()}
    model = dict(parent, entry_replies064=student)
    for bad in [parent, dict(model, entry_replies064=dict(student, local=True))]:
        with pytest.raises(ValueError, match="route-aware"):
            Search(dict(bad, entry_evidence064="leaf"))
    p, a, b = [tmp_path / name for name in ("candidate.pt", "ranks.pt", "leaf.pt")]
    torch.save(model, p)
    with pytest.raises(ValueError, match="route-aware"):
        evidence.build(p, "typo", a)
    evidence.build(p, "ranks", a)
    evidence.build(p, "leaf", b)
    evidence.setup(BASE, p, a, b, None)
    assert all(load_actor(path).search.entry_replies.exact for path in [a, b])
    assert not load_actor(a).search.entry_leaf_check
    assert load_actor(b).search.entry_leaf_check
    with pytest.raises(ValueError, match="mode"):
        evidence.setup(BASE, p, b, a, None)


@pytest.mark.skipif(
    not BASE.with_name("064P.pt").exists(), reason="requires trained 064P"
)
def test_masked_winning_attacks_are_retained():
    from scripts.teach_probe import best

    actor = load_actor(BASE.with_name("064P.pt"))
    commander = json.loads((HERE / "contrast_cases.jsonl").read_text().splitlines()[-1])
    for case in [*engineers(), commander]:
        v = observe(case["view"])
        assert best(v, invariant(actor, v, Random(64012))) == tuple(case["moves"][0])
