"""Public decision prefixes, combat marginals and paired training regressions."""

from dataclasses import replace
from random import Random
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from junqi.agents.inference import probabilities
from junqi.envs.game import deal, reconstruct, replay, rotate
from junqi.models.policy import load_actor
from junqi.search.evidence import Evidence, ORIGINS
from junqi.search.guard import Guard
from junqi.search.returns import ReturnNet, adjust, combat_mass
from junqi.search.sampling import Sampler, opening
from junqi.search.selfplay import generate
from junqi.search.tree import Simulation
from junqi.training.branches import batch
from junqi.training.returns import dataset, fit
from junqi.training.storage import append, records, save
from junqi.web.service import BUNDLED
from scripts.check_draws import alternative, compare

# Seed 281006, game 77. No enemy identity or later event is needed to
# reproduce the two decisions to send officers onto square 6.
OWN = [0] * 30 + [
    4, 1, 9, 1, 2, 10, 0, 3, 0, 10, 7, 5, 0, 1, 5,
    6, 0, 6, 0, 3, 8, 11, 2, 7, 2, 11, 12, 11, 3, 4,
]
PREFIX = (
    (32, 27, 1), (22, 27, 3), (31, 28, 3), (12, 17, 0), (40, 36, 0),
    (17, 21, 0), (36, 31, 0), (21, 27, 0), (35, 36, 0), (27, 32, 0),
    (36, 32, 3), (15, 21, 0), (33, 26, 3), (21, 26, 0), (31, 32, 0),
    (26, 28, 0), (32, 27, 0), (28, 27, 3), (30, 25, 1), (20, 25, 3),
    (45, 10, 1), (5, 11, 0), (50, 15, 0), (11, 15, 2), (15, 16, 1),
    (7, 11, 0), (16, 17, 0), (14, 13, 0), (17, 18, 1), (13, 18, 2),
    (18, 19, 1), (8, 7, 0), (19, 9, 1), (7, 9, 3), (10, 5, 0),
    (29, 26, 0), (39, 38, 0), (24, 34, 1), (38, 34, 3), (4, 9, 0),
    (44, 9, 1), (26, 28, 0), (9, 7, 0), (28, 27, 0), (49, 9, 0),
    (11, 7, 2), (7, 11, 0), (27, 26, 0), (9, 8, 0), (26, 21, 0),
    (54, 9, 0), (21, 27, 0), (11, 7, 0), (27, 28, 0), (5, 11, 0),
    (28, 25, 0), (41, 36, 0), (25, 50, 0), (7, 6, 2), (50, 46, 0),
    (11, 5, 0), (46, 42, 0), (36, 31, 0), (42, 48, 0), (8, 7, 0),
    (48, 42, 0), (9, 8, 0), (42, 46, 0), (5, 11, 0), (46, 50, 0),
)


def position(ply, mirror=False, side=0):
    def square(i):
        if mirror:
            i += 4 - 2 * (i % 5)
        return 59 - i if side else i

    events = []
    for k, (i, j, outcome) in enumerate(PREFIX[:ply - 1]):
        flags = [square(56) if k == 1 else -1, square(1) if k == 10 else -1]
        if side:
            flags.reverse()
        events.append([side ^ (k % 2), square(i), square(j), outcome, *flags])
    return reconstruct([OWN[square(i)] for i in range(60)], side, side, events)


@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("ply", [59, 71])
def test_avoid_probable_one_sided_loss(ply, mirror):
    torch.set_num_threads(1)
    v = position(ply, mirror)
    assert v == position(ply, mirror, 1)
    for name in ("TACTIC-012", "TACTIC-014"):
        if name not in BUNDLED:
            continue
        actor = load_actor(BUNDLED[name])
        target = 8 if mirror else 6
        if not mirror and (ply == 59 or name == "TACTIC-014"):
            old = probabilities(actor, v)
            assert v.actions[old.index(max(old))][1] == target
        actor.search.exchange_odds = True
        q = probabilities(actor, v)
        assert v.actions[q.index(max(q))][1] != target
        assert probabilities(actor, replace(v, actions=v.actions[::-1]))[::-1] == pytest.approx(q)


def test_mass_for_exchange_bomb_and_engineer_and_danger():
    b = [0] * 60
    b[5:9] = [1, -13, 6, 10]
    v = SimpleNamespace(board=b)
    guard = SimpleNamespace(known={6: {5, 6, 7, 10, 11}}, forced=set(), danger=set())
    # Unsupported ranks receive no mass, even if the classifier favours them.
    cells = {6: [10, 0, 0, 0, 1, 1, 2, 0, 0, 1, 3, 0]}
    actions = [(5, 6), (7, 6), (8, 6), (5, 10)]
    expected = np.array([[0, 3, 4, 1, 0], [0, 1, 5, 2, 0], [0, 0, 0, 8, 0], [8, 0, 0, 0, 0]])
    np.testing.assert_allclose(combat_mass(v, cells, guard, actions), expected / 8)
    ranked = dict.fromkeys(actions, 1.0)
    adjust(ranked, None, True, v, cells, guard, {})
    assert list(ranked.values()) == [1, 0.75, 1, 1]
    guard.danger.add(6)
    before = ranked.copy()
    adjust(ranked, None, True, v, cells, guard, {})
    assert ranked == before


def test_action_values_average_all_outcomes_with_exact_flag_return():
    net = ReturnNet().eval()
    with torch.no_grad():
        for parameter in net.parameters():
            parameter.zero_()
        net.head[-1].bias.copy_(torch.logit(torch.tensor([0.6, 0.8, 0.2, 0.4])))
        mass = torch.tensor([[[0.0, 0.25, 0.75, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 1.0]]])
        q, values = net(torch.zeros(1, 60, 36), torch.tensor([[[5, 6], [6, 1]]]),
                        torch.zeros(1, 2), mass)
    assert values[0, 0].tolist() == pytest.approx([0.6, 0.8, 0.2, 0.4, 1.0])
    assert q[0].tolist() == pytest.approx([0.35, 1.0])


def test_draw_experiment_never_changes_early_moves_or_existing_fights():
    v = position(59)
    assert alternative(None, v, (36, 31)) == (36, 31)
    assert alternative(None, replace(v, quiet=69), (7, 6)) == (7, 6)
    with pytest.raises(ValueError, match="two model opponents"):
        compare(dict(players=["human", "a"]), None, None)


def test_fit_public_action_values_and_check_offline_labels(tmp_path):
    games, pairs = tmp_path / "games", tmp_path / "pairs"
    base, out = tmp_path / "base.pt", tmp_path / "model"
    save(base, torch.load(BUNDLED["TACTIC-010"], weights_only=True) | dict(coverage=True, intercept=True))
    generate(BUNDLED["TACTIC-004"], games, 16, 91)
    recs = list(records(games))
    rows = batch(load_actor(base), recs, seed=15, stride=12)
    append(pairs, rows)
    data = dataset(base, [(games, pairs)])
    for row, labels in zip(rows, data[4], strict=True):
        rec = recs[row["game"] - 1]
        for action, label in zip(row["actions"], labels, strict=True):
            game = replay(rec, row["ply"])
            assert game.step(rotate(action, game.current_player()))[3] == label
    assert data[-1].tolist() == [row["game"] == 1 for row in rows]
    fit(base, data, out, epochs=1)
    torch.set_num_threads(1)
    actor = load_actor(out / "actor.pt")
    assert actor.search.exchange_odds and actor.search.returns is not None
    assert load_actor(out / "odds.pt").search.returns is None
    assert not load_actor(out / "value.pt").search.exchange_odds
    v = position(59)
    e = Evidence(v.history)
    assert len(e.options) == len(ORIGINS)
    sampler = Sampler(e, actor.search.distribution(e, v.history).tolist())
    rng = Random(1521)
    q = probabilities(actor, v)
    assert sum(q) == pytest.approx(1)
    allowed = Guard(v, e).allowed
    assert not any(p for a, p in zip(v.actions, q) if a not in allowed)
    assert probabilities(actor, replace(v, actions=v.actions[::-1]))[::-1] == pytest.approx(q)
    worlds = set()
    for _ in range(6):
        b = opening(v)
        for i, r in sampler.draw(rng).items():
            b[i] = -r
        worlds.add(tuple(b))
        obs = Simulation(b, v.history).decision()
        assert obs == v and probabilities(actor, obs) == q
    assert len(worlds) > 1
    invalid = tmp_path / "invalid"
    append(invalid, [dict(rows[0], scores=[1, 2])])
    with pytest.raises(ValueError, match="terminal returns"):
        dataset(base, [(games, invalid)])
    bad = tmp_path / "test"
    append(bad, [dict(players=["a", "b"], initial=deal(rng, "test"))])
    with pytest.raises(ValueError, match="training self-play"):
        dataset(base, [(bad, pairs)])
