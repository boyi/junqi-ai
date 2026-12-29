"""Paired 080 training, controls and information boundaries."""

import json
from pathlib import Path
from random import Random
from types import SimpleNamespace

import pytest
import torch

from junqi.agents.inference import probabilities
from junqi.envs.game import reconstruct
from junqi.models.policy import load_actor
from junqi.models.preference import SIZE, Preference, inputs, restore
from junqi.models.swing import WIDTH, Swing
from junqi.search.preference import prefer, select
from junqi.search.tree import Search
from scripts.afterstate_pairs import load
from scripts.fit_preferences import comparisons, fit, pairs, targets
from scripts.preference_data import identifiers
from scripts.preference_pairs import build, candidate
from scripts.preference_report import measure
from scripts.safe_replay import invariant
from scripts.teach_probe import best

ROOT = Path(__file__).parents[1] / "experiments"


def view(name):
    file = name if name.endswith("_case") else "deadline_cases"
    data = json.loads(Path(__file__).with_name(file + ".json").read_text())
    row = data[name] if file != name else data
    assert set(row) == {"own", "first", "events"}
    return reconstruct([0] * 30 + row["own"], 0, row["first"], row["events"])


def test_comparisons_share_army_and_observation():
    g = torch.tensor([0, 0, 0, 2, 3, 3])
    i, j, n = pairs(g)
    assert list(zip(i.tolist(), j.tolist())) == [(0, 1), (1, 2), (4, 5), (0, 2)]
    w = 1 / n.float()
    x = torch.arange(6 * 2 * 3).reshape(6, 2, 3)
    t = torch.tensor([[0.5, -0.5], [0, 0], [1, 0], [-1, 1], [0, 1], [1, 0]])
    design, y, weight = comparisons(x, t, w, g, True)
    assert torch.equal(design[12:], (x[i] - x[j]).flatten(0, 1))
    assert torch.equal(y[12:], ((t[i] - t[j] + 1) / 2).flatten())
    assert torch.allclose(
        weight.reshape(-1, 2).sum(1) * 5,
        torch.tensor(
            [1 / 3] * 3 + [1, 0.5, 0.5, 1 / 3, 1 / 3, 1.0, 1 / 3], dtype=torch.double
        ),
    )
    assert comparisons(x, t, w, g, False)[0].shape == (12, 3)
    t[0, 0] = -1
    with pytest.raises(ValueError, match="inconsistent"):
        comparisons(x, t, w, g, True)


@pytest.mark.parametrize("bad", [[], [1, 0], [2, 2, 2, 2], [[1, 2]]])
def test_reject_disordered_positions(bad):
    with pytest.raises(ValueError):
        pairs(torch.tensor(bad))


def test_repeat_targets_average_only_the_same_rank_source():
    y = torch.zeros(2, 7, 3)
    y[0, :, 1] = torch.tensor([0.5, 0.5, -1, 0.5, -0.5, -1, 0.5])
    y[1, :, 1] = -y[0, :, 1]
    assert targets(y, False).tolist() == [[0.5, -1.0], [-0.5, 1.0]]
    assert targets(y, True).tolist() == [[0.25, -0.5], [-0.25, 0.5]]
    with pytest.raises(ValueError):
        targets(y[:, :5], True)


def test_every_window_of_one_game_has_the_same_fold(tmp_path):
    keys = [["search", 10, 13], ["extra", 21, 125], ["search", 10, 170]]
    (tmp_path / "train.jsonl").write_text(
        "".join(json.dumps({"key": k}) + "\n" for k in keys)
    )
    folds = identifiers(tmp_path, "train", torch.tensor([0, 0, 1, 1, 2]))
    assert folds[0] == folds[1] == folds[-1]
    with pytest.raises(ValueError):
        identifiers(tmp_path, "train", torch.tensor([0, 1, 3]))


def test_hidden_outcomes_with_zero_support_have_no_effect():
    x = torch.zeros(2, 3, WIDTH)
    p = torch.zeros(2, 2, 3)
    p[:, :, 2] = 1
    x[:, 2, 1] = 2
    before = inputs(x, p)
    x[:, :2] = 10
    assert before.shape == (2, 2, SIZE) and torch.equal(inputs(x, p), before)
    assert torch.equal(before[:, :, :WIDTH], x[:, 2].unsqueeze(1).expand(-1, 2, -1))
    with pytest.raises(ValueError):
        inputs(x, p[:, 0])


def test_direct_fit_and_measured_selection():
    torch.set_num_threads(1)
    f = torch.zeros(4, 2, SIZE)
    f[::2, :, 3] = 1
    y = torch.zeros(4, 7, 3)
    y[::2, :, 1] = 1
    g = torch.tensor([0, 0, 1, 1])
    m = fit(f, y, torch.ones(4), g, "rank", 0.05)
    z = (m.transform(f) @ m.coefficients)[:, 0]
    assert z[0] > z[1]
    result = measure(z, y[:, 0, 1], g)
    assert result["correct"] == result["different"] == 2
    assert result["gain"] == 2 and not result["regret"]
    tie = measure(torch.zeros_like(z), y[:, 0, 1], g)
    assert tie["correct"] == 1 and not tie["chosen"]


def test_reject_corrupt_or_incomplete_weights():
    for key, t in [
        ("mean", torch.ones(SIZE)),
        ("scale", torch.zeros(SIZE, dtype=torch.double)),
        ("coefficients", torch.full((SIZE + 1,), torch.nan, dtype=torch.double)),
        ("extra", torch.zeros(2)),
    ]:
        state = Preference().state_dict()
        state[key] = t
        with pytest.raises(ValueError):
            restore(state)
    with pytest.raises(ValueError):
        restore({})


def test_two_scores_must_clear_quiet_and_original_attack():
    q, a, b = (20, 21), (15, 10), (25, 26)
    v = SimpleNamespace(quiet=48)

    def result(old, y, bounds=(4, 1, 3)):
        return prefer(v, old, [q, a, b], bounds, [[0.25, 0.02], y], [0.1, 0.2], [0, 0])

    assert result(q, [0.2, 0.1]) == b
    assert result(q, [0.2, 0.024]) == q
    assert result(q, [0.2, 0.2], (3, 1, 3)) == q
    assert result(a, [0.27, 0.25]) == a
    assert result(a, [0.41, 0.25]) == b
    assert prefer(v, a, [q, a], (1, 2, 3), [[-0.2, -0.05]], [0.5], [0]) == q
    assert prefer(v, a, [q, a], (1, 2, 3), [[-0.2, -0.049]], [0.5], [0]) == a


def test_early_risk_and_last_turn_sacrifice_limits():
    q, a = (20, 21), (15, 10)

    def result(clock, risk, loss=0.2, rank=2, n=5):
        v = SimpleNamespace(quiet=clock, board=[0] * 60)
        v.board[15], v.board[20] = rank, 9
        return prefer(v, q, [q, a], (n, 2, 3), [[0.21, 0.25]], [risk], [loss])

    assert result(12, 0.24) == a
    assert result(24, 0.25) == q
    assert result(48, 0.5) == q
    assert result(68, 0.5) == a
    assert result(69, 0.5, 0.024) == q
    assert result(69, 0.5, n=4) == q
    for rank in [1, 9, 10]:
        assert result(69, 0.5, rank=rank) == q
    assert select(None, SimpleNamespace(quiet=30), q, []) == q


def test_strict_payload_and_compatible_layouts(tmp_path):
    base = ROOT / "061.pt"
    if not base.is_file():
        pytest.skip("requires frozen 061")
    torch.set_num_threads(1)
    directory = ROOT / "preference"
    if not (directory / "rank.pt").exists():
        directory = tmp_path
        for k in ("rank", "repeat"):
            torch.save(Preference().state_dict(), directory / (k + ".pt"))
    a, b = tmp_path / "a.pt", tmp_path / "b.pt"
    build(base, directory, a, b)
    with pytest.raises(FileExistsError):
        build(base, directory, a, b)
    with pytest.raises(ValueError, match="parent"):
        candidate(a, directory / "rank.pt")
    with pytest.raises(ValueError, match="one paired"):
        Search(dict(load(a), swing079=Swing().state_dict()))
    with pytest.raises(ValueError, match="confirmation"):
        Search(dict(load(a), confirm_draw079=True))
    old = load_actor(base)
    for path in [a, b]:
        actor = load_actor(path)
        for k in [
            "loss_floor_case",
            "secure_case",
            "up464",
            "swing_case",
            "pass",
            "close",
        ]:
            v = view(k)
            p = invariant(actor, v, Random(800413))
            assert best(v, p) in v.actions
            if directory == tmp_path:
                assert p == probabilities(old, v)


def test_sealed_approaches_require_a_proof_and_no_mobile_clearer():
    from junqi.search.sealed_flag import sealed

    for flag in (1, 3):
        known = {flag: {12}, flag - 1: {11}, flag + 1: {11}, flag + 5: {11}}
        board = [0] * 60
        board[10] = 9
        board[56] = 1
        assert sealed(board, known)
        for kind in (1, 10):
            board[25] = kind
            assert not sealed(board, known)
        board[25] = 0
        assert not sealed(board, {**known, flag + 5: {11, 8}})
        assert not sealed(board, {**known, 4 - flag: {12, 2}})
        del known[flag]
        assert not sealed(board, known)


def test_sealed_flag_veto_preserves_other_attacks(tmp_path):
    from junqi.search.sealed_flag import preserve

    v = view("swing_case")
    quiet = [float(m == (19, 18)) for m in v.actions]
    attack = [float(m == (24, 54)) for m in v.actions]
    assert preserve(v, quiet, attack) is quiet
    assert preserve(v, attack, quiet) is quiet
    assert preserve(v, attack, attack) is attack

    base = ROOT / "061.pt"
    if not base.exists():
        pytest.skip("requires frozen 061")
    with pytest.raises(ValueError, match="sealed flag"):
        Search(dict(load(base), preserve_draw080=True))
    params = ROOT / "preference" / "rank.pt"
    if not params.exists():
        pytest.skip("requires learned 080 preferences")
    data = candidate(base, params)
    for key in (False, 1, "true"):
        with pytest.raises(ValueError, match="sealed flag"):
            Search(dict(data, preserve_draw080=key))
    raw, protected = tmp_path / "raw.pt", tmp_path / "protected.pt"
    torch.save(data, raw)
    torch.save(dict(data, preserve_draw080=True), protected)
    a, b = load_actor(raw), load_actor(protected)
    assert best(v, invariant(a, v, Random(81004))) == (24, 54)
    assert best(v, invariant(b, v, Random(81004))) == (19, 18)
    for k, m in [
        ("up464", (48, 43)),
        ("secure_case", (0, 1)),
        ("pass", (20, 5)),
        ("close", (46, 52)),
        ("loss_floor_case", (25, 10)),
    ]:
        u = view(k)
        assert best(u, invariant(b, u, Random(81004))) == m
        assert probabilities(a, u) == probabilities(b, u)
