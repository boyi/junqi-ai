"""Last quiet turn, using only what an actual player can reconstruct."""

import json
from pathlib import Path
from random import Random
from unittest.mock import patch

import pytest
import torch

from junqi.agents.inference import probabilities
from junqi.envs.game import reconstruct
from junqi.models.conversion import WIDTH, Conversion, features, restore
from junqi.models.policy import load_actor
from junqi.search.containment import mobility_bounds
from junqi.search.deadline import exposed, forecast, reconsider, select
from junqi.search.endgame import mobile
from junqi.search.evidence import Evidence, combat
from junqi.search.guard import Guard
from junqi.search.rescue import Defence
from junqi.search.tree import Search
from scripts.afterstate_pairs import load
from scripts.deadline_pairs import build, candidate, inputs
from scripts.safe_replay import alternate, invariant
from scripts.teach_probe import best


def view(name):
    r = json.loads(Path(__file__).with_name("deadline_cases.json").read_text())[name]
    assert set(r) == {"own", "first", "events"}
    return reconstruct([0] * 30 + r["own"], 0, r["first"], r["events"])


def test_all_possible_combat_branches_are_independent_of_army():
    v = view("up464")
    m = (48, 43)

    def vectors(u):
        ev = Evidence(u.history)
        known = Guard(u, ev).known
        outcomes = {combat(u.board[m[0]], r) for r in known[m[1]]}
        assert outcomes == {1, 2, 3}
        return [features(u, m, o, ev, known) for o in sorted(outcomes)]

    x = vectors(v)
    assert all(len(y) == WIDTH for y in x)
    assert len(set(map(tuple, x))) == 3
    seen = set()
    for army, other in alternate(v, Random(7842)):
        assert other == v and vectors(other) == x
        seen.add(tuple(army))
    assert len(seen) >= 2


def test_impossible_results_rejected():
    v = view("close")
    ev = Evidence(v.history)
    g = Guard(v, ev)
    assert g.known[50] == {7}
    for m, o in [((46, 50), 1), ((46, 50), 4), ((13, 18), 3)]:
        with pytest.raises(ValueError):
            features(v, m, o, ev, g.known)


@pytest.mark.parametrize(
    ("key", "old"), [("close", (46, 52)), ("close", (13, 8)), ("turn", (17, 16))]
)
def test_reduces_exposed_field_pieces_when_behind(key, old):
    v = view(key)
    ev = Evidence(v.history)
    g = Guard(v, ev)
    assert v.quiet == 68 and mobile(v.board, 0) + 2 <= mobility_bounds(ev)[0]
    weights = [float(m == old) for m in v.actions]
    chosen = best(v, reconsider(None, v, weights, weights))
    assert chosen != old and not v.board[chosen[1]]
    assert exposed(g, chosen) == 0
    assert Defence(v, g).check([chosen], 2, True)
    if not v.board[old[1]]:
        assert exposed(g, old) > 0


def test_no_early_change_or_interruption_of_a_possible_win():
    v = view("up464")
    old = (34, 9)
    assert v.quiet == 69
    r = json.loads(Path(__file__).with_name("deadline_cases.json").read_text())["up464"]
    earlier = reconstruct([0] * 30 + r["own"], 0, r["first"], r["events"][:-2])
    assert earlier.quiet == 67
    assert select(None, earlier, earlier.actions[0], []) == earlier.actions[0]
    with patch("junqi.search.deadline.analyze") as analysis:
        analysis.return_value.can_win = True
        assert select(None, v, old, []) == old
        analysis.assert_called_once_with(v, old)


@pytest.mark.parametrize(
    ("a", "b", "fight"), [(0.95, 0.59, False), (0.55, 0.91, False), (0.60, 0.61, True)]
)
def test_both_estimates_must_clear_the_threshold(a, b, fight):
    v = view("up464")
    old = (34, 9)

    class Policy:
        conversion = object()
        conversion_prior = False

    with patch("junqi.search.deadline.forecast") as model:
        model.side_effect = lambda *args: {
            m: [(1 - a, 0, a), (1 - b, 0, b)] for m in args[-1]
        }
        new = select(Policy(), v, old, [1.0] * len(v.actions))
        assert bool(v.board[new[1]]) == fight
        assert (new != old) == fight


def test_refuse_corrupt_model():
    weights = Conversion().state_dict()
    assert not restore(weights).training
    for value in [
        torch.zeros(WIDTH),
        torch.full((WIDTH,), torch.nan),
        torch.ones(WIDTH + 1),
    ]:
        with pytest.raises(ValueError):
            restore(dict(weights, scale=value))
    with pytest.raises(ValueError):
        restore({})


def test_reject_missing_initiative_swap(tmp_path):
    path = tmp_path / "short"
    path.write_text('{"key":[],"pair":[]}\n')
    with pytest.raises(ValueError, match="initiative"):
        list(inputs(path))


def test_build_and_masked_search(tmp_path):
    root = Path(__file__).parents[1] / "experiments"
    parent = root / "061.pt"
    if not parent.is_file():
        pytest.skip("requires frozen 061")
    torch.set_num_threads(1)
    weights = root / "conversion.pt"
    trained = weights.is_file()
    if not trained:
        weights = tmp_path / "critic.pt"
        torch.save(Conversion().state_dict(), weights)
    full, prior = tmp_path / "full.pt", tmp_path / "prior.pt"
    build(parent, weights, full, prior)
    with pytest.raises(FileExistsError):
        build(parent, weights, full, prior)
    with pytest.raises(ValueError, match="parent"):
        candidate(full, weights)
    with pytest.raises(ValueError, match="prior control"):
        Search(dict(load(parent), conversion_prior078=True))
    payload = load(full)
    del payload["engagement061"]
    with pytest.raises(ValueError):
        Search(payload)
    control = load_actor(parent)
    model = load_actor(full)
    ablation = load_actor(prior)
    for key, expected in [
        ("close", (13, 18)),
        ("up464", (48, 43)),
        ("pass", (20, 5)),
        ("turn", (17, 13)),
    ]:
        v = view(key)
        m = best(v, invariant(model, v, Random(7836)))
        if trained or key in ("close", "turn"):
            assert m == expected
        if key == "up464":
            e = Evidence(v.history, stable_sampling=True)
            g = Guard(v, e)
            values = forecast(
                model.search, model.search.conversion, v, e, g.known, [(48, 43)]
            )
            assert all(sum(x) == pytest.approx(1) for x in values[48, 43])
            with patch("junqi.search.deadline.forecast", side_effect=AssertionError):
                assert best(v, invariant(ablation, v, Random(7804))) in (
                    (48, 43),
                    (42, 43),
                )
        if key == "close":
            assert best(v, probabilities(control, v)) == (46, 52)
    from junqi.search.sampling import opening

    start = reconstruct(opening(v), 0, 0, [])
    assert probabilities(model, start) == probabilities(control, start)
