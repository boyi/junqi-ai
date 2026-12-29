import json
from pathlib import Path
from random import Random
from types import SimpleNamespace

import pytest
import torch

from junqi.models.contrast import SAMPLES, WIDTH, ContrastValue, event, rollout
from junqi.models.policy import load_actor
from junqi.search import contrast
from junqi.search.commitment import proposal
from junqi.search.tree import Search, Simulation
from scripts.commitment_data import event as original_event
from scripts.contrast_pairs import build
from scripts.fit_entry_contrast import data, fit, losses
from scripts.pursuit_pairs import load
from scripts.safe_replay import invariant
from scripts.sampling_replay import observe
from scripts.teach_probe import best

HERE = Path(__file__).parent
ROOT = HERE.parent
BASE = ROOT / "experiments/061.pt"


def examples(n=7):
    rng = torch.Generator().manual_seed(63031)
    x = torch.rand(n, 2 * SAMPLES, WIDTH, generator=rng)
    for i in (0, 4):
        x[:, :, i : i + 4] = torch.nn.functional.one_hot(
            torch.randint(4, (n, 2 * SAMPLES), generator=rng), 4
        ).float()
    x[:, :SAMPLES, 8] = 1
    x[:, SAMPLES:, 8] = 0
    return x


def test_untrained_model_is_a_paired_mean_and_permutation_invariant():
    x = examples()
    net = ContrastValue()
    gain, reply = net(x)
    expected = (x[:, :, 10::2] - x[:, :, 9::2]).mean((1, 2))
    assert torch.allclose(gain, expected, atol=1e-6)
    assert torch.allclose(reply, x[:, :, :8].mean(1).reshape(-1, 2, 4))
    assert torch.allclose(reply.sum(-1), torch.ones(len(x), 2))
    with torch.no_grad():
        net.mass.weight.normal_()
        net.correction.weight.normal_()
    a, b = net(x)
    c, d = net(x.flip(1))
    assert torch.allclose(a, c, atol=1e-6)
    assert torch.allclose(b, d, atol=1e-6)


def test_different_labels_use_exactly_the_same_rollouts(tmp_path):
    x = examples(2)
    rows = [
        {
            "x": item.tolist(),
            "full": {"gain": 1, "reply": [2, 3]},
            "fast": {"gain": -1, "reply": [1, 0]},
        }
        for item in x
    ]
    path = tmp_path / "train.jsonl"

    def write():
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))

    write()
    full, fast = [data([tmp_path], "train", k) for k in ("full", "fast")]
    assert torch.equal(full[0], fast[0])
    assert torch.equal(full[1], -fast[1])
    net = ContrastValue()
    sum(losses(net, full)).backward()
    for p in net.parameters():
        assert p.grad.isfinite().all() and p.grad.abs().sum() > 0
    for sample, sign in ((full, 1), (fast, -1)):
        trained, epoch = fit(sample, sample)
        assert 0 < epoch <= 120
        assert (trained(sample[0])[0] * sign > 0).all()
    rows[1]["x"] = [[1.0] * WIDTH] * (2 * SAMPLES)
    write()
    with pytest.raises(ValueError, match="paired"):
        data([tmp_path], "train", "full")


def test_event_recognizes_exchange_response_and_holding():
    for first, dest, reply, expected in [
        (2, 0, 1, 0),
        (3, 0, 1, 1),
        (1, 6, 1, 2),
        (0, 6, 3, 2),
        (1, 5, 1, 3),
        (1, 6, 2, 3),
    ]:
        line = [(0, 5, 6, first), (1, 7, dest, reply)]
        assert event(line) == expected == original_event(line)


def test_incomplete_sampling_falls_back_and_high_confidence_skips(monkeypatch):
    plan = {"x": [0.79], "moves": [(5, 6), (5, 10)]}
    monkeypatch.setattr(contrast, "proposal", lambda *args: plan)

    def fail(*args):
        raise ArithmeticError("unstable quotas")

    v = SimpleNamespace(actions=plan["moves"])
    scores = [0.9, 0.1]
    monkeypatch.setattr(contrast, "rollout", fail)
    assert contrast.reconsider(None, v, scores, None) is scores
    plan["x"] = [0.8]
    monkeypatch.setattr(contrast, "rollout", lambda *args: pytest.fail("unexpected"))
    assert contrast.reconsider(None, v, scores, None) is scores


def test_old_search_never_accepts_a_partial_checkpoint():
    old = load(ROOT / "junqi/web/tactic010.pt")
    with pytest.raises(ValueError, match="contrast"):
        Search(dict(old, contrast063=ContrastValue().state_dict()))


@pytest.mark.skipif(not BASE.exists(), reason="requires 061")
def test_counterfactual_armies_never_use_the_hidden_setup():
    row = json.loads((HERE / "arsenal_entrances.json").read_text())
    v = observe(row["view"])
    b = row["referee"] + row["view"]["own"]
    other = b.copy()
    other[0], other[6] = other[6], other[0]
    actor = load_actor(BASE)
    attack = (5, 0)
    wait = next(m for m in v.actions if m[1] > 9)
    xs, actual = [], []
    for board in (b, other):
        s = Simulation(board, v.history)
        assert s.decision() == v
        xs.append(rollout(actor, s.decision(), [attack, wait]))
        s.move(attack)
        actual.append(event(s.prefix))
    assert actual == [3, 0]
    assert torch.equal(xs[0], xs[1])
    assert xs[0].shape == (2 * SAMPLES, WIDTH)
    assert torch.equal(xs[0][:, 8], torch.tensor([1.0] * SAMPLES + [0.0] * SAMPLES))
    with pytest.raises(ValueError, match="distinct"):
        rollout(actor, v, [attack, attack])


@pytest.mark.skipif(not BASE.exists(), reason="requires 061")
def test_standard_safety_and_masking_apply_to_positive_predictions(tmp_path):
    model = ContrastValue()
    with torch.no_grad():
        model.correction.bias.fill_(1.5)
    w = tmp_path / "head.pt"
    path = tmp_path / "variant.pt"
    torch.save(model.state_dict(), w)
    build(BASE, w, path)
    base, challenger = map(load_actor, [BASE, path])
    v = observe(json.loads((HERE / "commitment_race.json").read_text()))
    original = best(v, invariant(base, v, Random(63011)))
    alt = best(v, invariant(challenger, v, Random(63011)))
    assert original == (9, 8)
    assert alt == proposal(base, v, original)["moves"][1] == (9, 13)
    bad = dict(load(path), commitment062={})
    with pytest.raises(ValueError):
        Search(bad)


def test_crossed_draws_separate_posterior_dependence_and_randomness():
    from scripts.contrast_resample import summarize

    rows = []
    for case in range(3):
        for seed in range(2):
            for source in range(2):
                # First case tracks the posterior, second only the seed.
                # The third is an interaction, with no stable preference.
                win = (source, seed, seed ^ source)[case]
                rows.append(
                    {
                        "key": [case, seed, source, 0],
                        "lines": [{"score": 1 - win}, {"score": win}],
                    }
                )
    stats = summarize(rows, 1)
    assert stats["source_at_seed_0_flips"] == stats["seed_at_source_1_flips"] == 2
    assert stats["stable_opposition"] == stats["pooled_flips"] == 1
    assert stats["both_seeds_flip"] == 2
    assert stats["pooled_ties"] == 2
    with pytest.raises(ValueError, match="duplicate"):
        summarize(rows + [rows[0]], 1)
    with pytest.raises(ValueError, match="incomplete"):
        summarize(rows[:-1], 1)


def test_agreement_filter_requires_both_rank_distributions(monkeypatch):
    net = ContrastValue().eval()
    actor = SimpleNamespace(search=SimpleNamespace(contrast=net, confirm_contrast=True))
    moves = [(5, 6), (5, 10)]
    x = examples(1)[0]
    # A strong improvement in one half hides deterioration in the other.
    x[:SAMPLES, 9::2], x[:SAMPLES, 10::2] = 0.0, 1.0
    x[SAMPLES:, 9::2], x[SAMPLES:, 10::2] = 0.5, 0.25
    tags = []
    monkeypatch.setattr(
        contrast, "proposal", lambda *args: {"moves": moves, "x": [0.5]}
    )

    def sample(*args, tag="paired063"):
        tags.append(tag)
        return x if tag == "paired063" else x.flip(0)

    monkeypatch.setattr(contrast, "rollout", sample)
    forecast = contrast.evaluate(actor, None, moves[0])
    assert tags == ["paired063", "confirm063"]
    assert forecast["gain"] == pytest.approx(0.375)
    assert forecast["checks"] == pytest.approx([1, -0.25])
    assert not forecast["use"]
    x[SAMPLES:, 10::2] = 0.75
    assert contrast.evaluate(actor, None, moves[0])["use"]
    with pytest.raises(ValueError, match="incomplete"):
        contrast.by_source(net, x[1:], x)


@pytest.mark.skipif(not BASE.exists(), reason="requires 061")
def test_confirmation_preserves_checkpoint_and_reference_identity(tmp_path):
    from scripts.contrast_pairs import setup

    w = tmp_path / "w.pt"
    u = tmp_path / "u.pt"
    robust = tmp_path / "r.pt"
    torch.save(ContrastValue().state_dict(), w)
    build(BASE, w, u)
    build(BASE, w, robust, confirm=True)
    setup(BASE, u, u, robust, None)
    with pytest.raises(ValueError, match="reuse"):
        setup(BASE, u, u, u, None)
    for bad in (False, 1, "true"):
        with pytest.raises(ValueError, match="confirmation"):
            Search(dict(load(u), confirm063=bad))
    with pytest.raises(ValueError, match="confirmation"):
        Search(dict(load(BASE), confirm063=True))


def test_matched_sources_use_same_randomness_without_experimental_weights(monkeypatch):
    from junqi.models import contrast as model

    class Uniform:
        def __init__(self):
            self.search = SimpleNamespace(
                distribution=lambda ev, history: torch.full((25, 12), 1 / 12),
                replies=self,
                leaf=None,
                value=lambda boards: torch.zeros(len(boards)),
            )

        def __call__(self, inputs):
            return torch.zeros_like(inputs.mask, dtype=torch.float32)

    monkeypatch.setattr(model, "posterior", lambda *args: torch.ones(25, 12))
    actor = Uniform()
    row = json.loads((HERE / "arsenal_entrances.json").read_text())
    v = observe(row["view"])
    initial = row["referee"] + row["view"]["own"]
    twin = initial.copy()
    twin[0], twin[6] = twin[6], twin[0]
    move = (5, 0)
    alt = next(m for m in v.actions if m[1] > 9)
    xs = []
    for b in (initial, twin):
        masked = Simulation(b, v.history).decision()
        assert masked == v
        xs.append(rollout(actor, masked, [move, alt]))
    assert torch.equal(xs[0], xs[1])
    # Identical distributions and seeds must generate the same paired branches.
    assert torch.equal(xs[0][:SAMPLES, :8], xs[0][SAMPLES:, :8])
    assert torch.equal(xs[0][:SAMPLES, 9:], xs[0][SAMPLES:, 9:])
    assert torch.equal(xs[0][:SAMPLES, 8] - xs[0][SAMPLES:, 8], torch.ones(SAMPLES))

    calls = []
    actor.search.contrast = None

    def select_first(a, view):
        assert a is actor and view != v
        calls.append(view)
        return [1.0] * len(view.actions)

    monkeypatch.setattr("junqi.agents.inference.probabilities", select_first)
    full = []
    for b in (initial, twin):
        calls.clear()
        masked = Simulation(b, v.history).decision()
        full.append(rollout(actor, masked, [move, alt], full_through=4))
        assert calls and len(set(calls)) == len(calls)
    assert torch.equal(full[0], full[1])


def test_public_crossover_examples_contain_only_predecision_views():
    from junqi.models.pursuit import routes

    cases = list(
        map(json.loads, (HERE / "contrast_cases.jsonl").read_text().splitlines())
    )
    assert len({case["case"] for case in cases}) == len(cases) == 20
    for case in cases:
        assert set(case) == {"case", "view", "moves"}
        v = observe(case["view"])
        attack, wait = map(tuple, case["moves"])
        assert attack in routes(v)
        assert wait in v.actions and wait not in routes(v)


def test_engineer_diagnostics_reconstruct_only_public_positions():
    from junqi.models.pursuit import routes

    cases = list(
        map(json.loads, (HERE / "contrast_engineers.jsonl").read_text().splitlines())
    )
    assert [c["case"] for c in cases] == [26, 29]
    for case in cases:
        assert set(case) == {"case", "view", "moves"}
        assert set(case["view"]) == {"own", "events", "first"}
        v = observe(case["view"])
        i, j = map(tuple, case["moves"])
        assert v.board[i[0]] == 1 and i[0] == j[0]
        assert i in routes(v) and j in v.actions and j not in routes(v)
        for depth in (0, 1.5, 9, True):
            with pytest.raises(ValueError, match="depth"):
                rollout(None, v, [i, j], full_through=depth)
        recursive = SimpleNamespace(search=SimpleNamespace(contrast=ContrastValue()))
        with pytest.raises(ValueError, match="frozen"):
            rollout(recursive, v, [i, j], full_through=4)
