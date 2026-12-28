"""A match series never receives a previous opponent's private setup."""

import json
from pathlib import Path
from random import Random

import pytest
import torch

from junqi.agents.inference import SeriesPlayer
from junqi.envs.game import deal, private_setup
from junqi.models.army import CHANNELS, REFLECT, Army, features, transcript
from junqi.models.formation import distribution, restore_into
from junqi.search.evidence import ORIGINS, Evidence
from junqi.search.habits import Habit, forecast, record
from junqi.search.joint import LAYOUTS, SHIELD
from junqi.search.tree import Search
from junqi.training.games import Table, play
from scripts.army_examples import batch
from scripts.habit_audit import alternative
from scripts.habit_series import deal_series, schedule
from scripts.safe_replay import invariant
from scripts.sampling_replay import observe
from scripts.teach_probe import best

CASE = json.loads(Path(__file__).with_name("habit_case.json").read_text())
ROOT = Path(__file__).parents[1]


def test_habit_uses_training_prior_only_once_and_can_switch():
    start = Habit()
    assert start.rate == 0.5 and start.update(0.25) == start
    assert start.update(1).rate == pytest.approx(1 - start.update(0).rate)
    changed = start
    for _ in range(12):
        changed = changed.update(1)
    assert 0.75 < changed.rate < 1
    for _ in range(4):
        changed = changed.update(0)
    assert 0 < changed.rate < 0.5
    assert start.rate == 0.5
    for x in (float("nan"), -1, 1.1):
        with pytest.raises(ValueError):
            start.update(x)
    with pytest.raises(ValueError):
        Habit((0.5,) * 25)


def test_prior_changes_relative_odds_but_never_legal_support():
    net = Army().eval()
    v = observe(CASE["view"])
    ev = Evidence(v.history)
    q = distribution(net, v, ev, encode=features)
    shield = SHIELD.bool()
    assert 0 < q[shield].sum() < 1
    for h in (Habit(), Habit().update(1), Habit().update(0)):
        p = forecast(net, v, ev, h)
        assert p.sum().item() == pytest.approx(1)
        assert torch.equal(q > 0, p > 0)
        for group, k in ((shield, 3 * h.rate), (~shield, 1 - h.rate)):
            assert torch.allclose(
                p[group],
                q[group]
                * k
                / (3 * h.rate * q[shield].sum() + (1 - h.rate) * q[~shield].sum()),
            )


def test_army_readout_is_reflection_equivariant():
    v = observe(CASE["view"])
    x = torch.tensor([features(v, Evidence(v.history))])
    assert x.shape == (1, 25, CHANNELS)
    net = Army().eval()
    mask = torch.ones(1, len(LAYOUTS), dtype=torch.bool)
    mirrored = [
        LAYOUTS.index((4 - f, *sorted(REFLECT[i] for i in mines)))
        for f, *mines in LAYOUTS
    ]
    assert torch.allclose(
        net(x, mask), net(x[:, REFLECT], mask)[:, mirrored], atol=1e-6
    )


def test_completed_game_in_swapped_seats():
    a = CASE["games"][0]
    v = transcript(**a)
    assert not v.actions

    def flip(x):
        return 59 - x if x >= 0 else x

    other = transcript(
        a["own"][::-1],
        1 - a["side"],
        1 - a["first"],
        [
            (1 - p, 59 - i, 59 - j, k, flip(b), flip(r))
            for p, i, j, k, r, b in a["events"]
        ],
    )
    assert other == v
    assert len(v.history) == len(a["events"])
    # A board-reveal field is not part of the API.
    with pytest.raises(TypeError):
        transcript(**a, initial=[])


def test_hidden_swaps_in_completed_games_and_end_examples():
    rng = Random(72307)
    games = [
        Table(i, deal(rng, "train"), i % 2, ("random", "random")) for i in range(10)
    ]
    play(games, {}, rng)
    rows = [g.record() for g in games]
    x, allowed, targets, truth = batch(rows)
    assert x.shape == (len(truth), len(ORIGINS), CHANNELS)
    assert allowed[range(len(truth)), truth].all()
    assert (~targets.any(1)).sum() == 2 * len(rows)
    model = Army().eval()
    changed = 0
    for r in rows:
        for side in (0, 1):
            twin = alternative(r, side)
            if not twin:
                continue
            other, _ = twin
            assert r["initial"] != other["initial"]
            changed += 1

            def prior(row, side=side):
                return record(
                    model,
                    Habit(),
                    private_setup(row["initial"], side),
                    side,
                    row["first"],
                    row["events"],
                )

            assert prior(r) == prior(other)
    assert changed > 0


def test_schedule_and_checkpoint_validation():
    jobs = list(schedule(71009, 2))
    assert len({(group, i) for group, i, _ in jobs}) == len(jobs) == 16
    assert len({seed for _, _, seed in jobs}) == len(jobs)
    assert len(deal_series("web-scatter", 0, 77203)) == 8
    state = Army().state_dict()
    payload = torch.load(
        ROOT / "junqi/web/tactic010.pt", map_location="cpu", weights_only=True
    )
    with pytest.raises(ValueError, match="needs 051"):
        Search(dict(payload, army053=state))
    state["token.0.weight"][0, 0] = float("nan")
    with pytest.raises(ValueError, match="parameter"):
        restore_into(Army(), state)
    with pytest.raises(ValueError, match="requires an adaptive"):
        SeriesPlayer(ROOT / "junqi/web/tactic010.pt")


def test_history_changes_search_and_reset_reproduces_first_game():
    model = ROOT / "experiments/053.pt"
    if not model.exists():
        pytest.skip("optional 053 weights")
    torch.set_num_threads(1)
    player = SeriesPlayer(model)
    v = observe(CASE["view"])

    def choice():
        return list(best(v, invariant(player.actor, v, Random(71602))))

    assert choice() == CASE["moves"][1]
    for game in CASE["games"]:
        player.finish_game(**game)
    assert player.actor.search.habit.rate == pytest.approx(0.76924649, abs=1e-6)
    assert choice() == CASE["moves"][2] != CASE["moves"][1]
    player.reset()
    assert choice() == CASE["moves"][1]


def test_switch_filter_and_vectorized_replay_forecasts():
    from scripts.habit_shift import predict, transition

    assert transition(0.5, 0.25) == pytest.approx(0.5)
    assert transition(0.5, 1) == pytest.approx(1 - transition(0.5, 0))
    assert transition(0.7, 0.25) < 0.7
    v = observe(CASE["view"])
    ev = Evidence(v.history)
    net = Army().eval()
    q = distribution(net, v, ev, encode=features)
    h = Habit().update(0.2)
    cells = [2, 6, 9]
    predicted = predict([(q, cells)], [0.5, h.rate])[0]
    from junqi.search.joint import MINES

    assert torch.allclose(
        predicted[:, 1], (forecast(net, v, ev, h) @ MINES.double())[cells]
    )
