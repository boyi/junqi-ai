import json
from copy import deepcopy
from pathlib import Path
from random import Random
from types import SimpleNamespace

import pytest
import torch

from junqi.models import entry_replies, tempo
from junqi.models.policy import load_actor
from junqi.search.tree import Search, Simulation
from junqi.training.storage import records
from scripts import fit_tempo, tempo_audit, tempo_pairs, tempo_traces
from scripts.pursuit_pairs import load
from scripts.safe_replay import alternate, invariant
from scripts.sampling_replay import observe

HERE = Path(__file__).parent
EXP = HERE.parent / "experiments"


class Uniform:
    def __init__(self):
        self.search = SimpleNamespace(replies=self)

    def __call__(self, x):
        return torch.zeros_like(x.mask, dtype=torch.float32).masked_fill(
            ~x.mask, -torch.inf
        )


def views():
    return [observe(row["view"]) for row in records(HERE / "tempo_cases.jsonl")]


def test_pool_compares_competitors_only_and_padding_cannot_vote():
    z = torch.tensor([[[1.0, 2.0], [3.0, 1.0], [6.0, 2.0], [-torch.inf, -torch.inf]]])
    group = torch.tensor([[0, 0, 3, 0]])
    assert tempo.pool(z, group).tolist() == [[[3, 2], [3, 2], [6, 2], [0, 0]]]
    x, legal, cells = tempo.inputs(Uniform(), views())
    net = tempo.Tempo()
    assert x.shape[-1] == tempo.WIDTH and not legal.all()
    original = net(x, legal, cells)
    assert (
        torch.isfinite(original[legal]).all() and torch.isneginf(original[~legal]).all()
    )
    x[~legal] = 999
    cells[~legal] = 0
    p = torch.randperm(legal.size(1))
    assert torch.allclose(
        net(x[:, p], legal[:, p], cells[:, p]), original[:, p], atol=1e-6
    )
    row = views()[0]
    assert torch.allclose(
        net(*tempo.inputs(Uniform(), [row]))[0],
        original[0, : len(row.actions)],
        atol=1e-6,
    )


def test_source_destination_marginals_sum_all_matching_actions():
    x = torch.tensor([[0.0, 0.0, 0.0, -torch.inf]], requires_grad=True)
    cells = torch.tensor([[[5, 6], [5, 7], [8, 6], [5, 6]]])
    value = fit_tempo.loss(x, torch.tensor([0]), cells)
    assert torch.allclose(
        value, torch.log(torch.tensor(3.0)) + 0.5 * torch.log(torch.tensor(1.5))
    )
    value.backward()
    assert torch.isfinite(x.grad).all() and x.grad[0, 3] == 0


def test_tempo_policy_uses_observation_only():
    v = views()[0]
    boards = {tuple(b) for b, u in alternate(v, Random(652)) if u == v}
    assert len(boards) > 1
    sims = [Simulation(list(b), v.history) for b in sorted(boards)[:2]]
    assert all(s.decision() == v for s in sims)
    entry_replies.advance(Uniform(), tempo.Tempo(), sims)
    assert sims[0].prefix[0][1:3] == sims[1].prefix[0][1:3]


def test_equal_budget_fits_are_reproducible():
    data = fit_tempo.batch(Uniform(), [(v, 0, 3, 0) for v in views()])
    more = fit_tempo.batch(Uniform(), [(views()[0], 1, 4, 1)])
    trained = []
    for augmented in (False, True):
        params = [
            fit_tempo.train([[data], [more]], [data], augmented, epochs=1)
            for _ in range(2)
        ]
        assert all(torch.equal(params[0][k], w) for k, w in params[1].items())
        trained.append(params[0])
    assert any(not torch.equal(a, trained[1][k]) for k, a in trained[0].items())
    with pytest.raises(ValueError):
        fit_tempo.train([[data], []], [data], True)


def test_reject_crossed_checkpoints_and_invalid_weights():
    payload = load(HERE.parent / "junqi/web/tactic010.pt")
    with pytest.raises(ValueError, match="tempo"):
        Search(dict(payload, tempo065={}))
    state = tempo.Tempo().state_dict()
    state["encoder.0.bias"][0] = float("nan")
    with pytest.raises(ValueError, match="parameter"):
        tempo.restore(state)


def test_extra_validates_only_off_line_labels(monkeypatch):
    actor = Uniform()
    actor.search.entry_replies = entry_replies.EntryReplies()
    fixture = json.loads((HERE / "arsenal_entrances.json").read_text())
    v = observe(fixture["view"])
    b = fixture["referee"] + fixture["view"]["own"]

    def step(sim, index):
        if not sim.game.is_terminal():
            sim.move(sim.decision().actions[index])

    lines = []
    for m in v.actions[:2]:
        s = Simulation(b, v.history)
        s.move(m)
        for _ in range(3):
            step(s, 0)
        lines.append(s.prefix)
    row = {
        "view": fixture["view"],
        "moves": v.actions[:2],
        "key": ["case", 0],
        "draws": [{"army": b[:30], "lines": lines}],
    }
    monkeypatch.setattr(tempo_traces, "examples", lambda *a: [])
    seen = []

    def oracle(a, view):
        seen.append(view)
        return view.actions[0]

    monkeypatch.setattr(tempo_traces, "choose", oracle)

    def play(a, net, sims):
        for sim in sims:
            step(sim, -1)

    monkeypatch.setattr(tempo_traces, "advance", play)
    monkeypatch.setattr(tempo_audit, "advance", play)
    ann = tempo_traces.corrections(row, actor, actor, False)
    training = list(tempo_traces.extra(row, ann))
    assert training and set(seen) == {v for v, *_ in training}
    assert all(y == 0 and ply in (3, 4) for v, y, ply, branch in training)
    assert all(group[0] is None for group in ann["labels"])
    audit = tempo_audit.run_policy(actor, row, lambda v: oracle(actor, v))
    assert sum(q["shifted"] for line in audit for q in line) == len(training)
    for change in ("key", "labels", "lines"):
        broken = deepcopy(ann)
        if change == "key":
            broken["key"] = []
        elif change == "labels":
            broken["labels"][0][0] = (0, 1)
        else:
            broken["lines"][0] = broken["lines"][0][:1]
        with pytest.raises(ValueError):
            list(tempo_traces.extra(row, broken))


@pytest.mark.skipif(not (EXP / "065.pt").is_file(), reason="requires trained weights")
def test_matching_model_and_masked_decision():
    args = [EXP / (tag + ".pt") for tag in ("061", "064", "064P", "065S", "065")]
    tempo_pairs.setup(*args, None)
    with pytest.raises(ValueError, match="designated"):
        tempo_pairs.setup(*args[:3], args[4], args[3], None)
    original = load(args[1])
    candidate = load(args[-1])
    with pytest.raises(ValueError, match="tempo"):
        Search(dict(original, tempo065=candidate["tempo065"]))
    with pytest.raises(ValueError, match="tempo"):
        Search(dict(candidate, confirm063=True))
    assert load_actor(args[0]).search.entry_replies is None
    for actor in (load_actor(args[3]), load_actor(args[4])):
        assert isinstance(actor.search.entry_replies, tempo.Tempo)
        for v in views():
            invariant(actor, v, Random(65074))


@pytest.mark.skipif(not (EXP / "065P.pt").is_file(), reason="requires trained 065P")
def test_guarded_version_checks_only_the_unweighted_leaf(tmp_path):
    from junqi.search.contrast import evaluate
    from scripts import tempo_gate
    from scripts.teach_probe import best

    base, main, gate = [EXP / (k + ".pt") for k in ("061", "065", "065P")]
    with pytest.raises(ValueError, match="augmented"):
        tempo_gate.build(EXP / "065S.pt", tmp_path / "wrong.pt")
    with pytest.raises(ValueError, match="already"):
        tempo_gate.build(gate, tmp_path / "duplicate.pt")
    with pytest.raises(ValueError, match="final-horizon"):
        tempo_gate.setup(base, main, main, None)
    tempo_gate.setup(base, main, gate, None)
    original = load_actor(main)
    checked = load_actor(gate)
    assert not original.search.entry_leaf_check
    assert checked.search.entry_leaf_check
    for row in records(HERE / "tempo_cases.jsonl"):
        v = observe(row["view"])
        attack = tuple(row["moves"][0])
        raw = evaluate(original, v, attack)
        test = evaluate(checked, v, attack)
        assert raw["gain"] == test["gain"] and raw["reply"] == test["reply"]
        assert test["use"] == (raw["use"] and test["checks"][0] > 0.04)
        assert (
            best(v, invariant(checked, v, Random(65042)))
            == test["moves"][int(test["use"])]
        )
