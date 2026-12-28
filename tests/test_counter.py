"""Referee cross-checks for public counterattack estimates."""

import json
from pathlib import Path
from random import Random
from types import SimpleNamespace

import pytest
from junqi._engine import Game, counterattacks

from junqi.envs.game import BASES
from junqi.search.exchange import exchange, values

WEB = Path(__file__).parents[1] / "junqi/web"
COST = values(json.loads((WEB / "exchange037.json").read_text())["material"])


def board(pieces):
    return [pieces.get(i, 0) for i in range(60)]


def masked(b):
    return [-13 if r < 0 else r for r in b]


def test_leaving_a_railway_exposes_a_stationary_marshal():
    w = board({58: 12, 1: -12, 25: -10, 30: 2, 35: 9, 4: -3})
    risk = COST[9] - COST[10]
    open_line, shelter = counterattacks(masked(w), [w], [(30, 31), (35, 36)], COST)
    assert open_line == pytest.approx((0, 0, risk))
    assert shelter == (0, 0, 0)


def test_one_counter_even_when_both_officers_are_loose():
    w = board({58: 12, 1: -12, 25: -10, 29: -10, 30: 9, 39: 8, 4: -3})
    gain, local, full = counterattacks(masked(w), [w], [(39, 34)], COST)[0]
    assert gain == 0
    assert local == pytest.approx(COST[8] - COST[10])
    assert full == pytest.approx(COST[9] - COST[10])


def test_shared_recovery_cannot_pick_a_different_piece_for_each_attacker():
    # Enemy 25x30 survives as either 6 or 9. Recovering with a bomb is best
    # on average. If we knew it was a 6 we would use 31 instead.
    worlds = [
        board({58: 12, 1: -12, 25: -r, 30: 4, 31: 7, 35: 10, 43: 2}) for r in (6, 9)
    ]
    v = masked(worlds[0])
    for w in worlds:
        assert counterattacks(v, [w], [(43, 48)], COST)[0] == (0, 0, 0)
    loss = (COST[4] - COST[6] + COST[10]) / 2
    assert counterattacks(v, worlds, [(43, 48)], COST)[0] == pytest.approx((0, 0, loss))


def test_masks_costs_and_moves_are_validated():
    w = board({58: 12, 1: -12, 25: -3, 30: 4, 2: 3})
    v = masked(w)
    for view, worlds, action, cost in [
        (w, [w], (30, 25), COST),
        (v, [], (30, 25), COST),
        (v, [v], (30, 25), COST),
        (v, [w], (2, 1), COST),
        (v, [w], (30, 60), COST),
        (v, [w], (30, 25), [0] * 12),
        (v, [w], (30, 25), [0] + [float("nan")] * 11),
    ]:
        with pytest.raises(ValueError):
            counterattacks(view, worlds, [action], cost)


def balance(b):
    return sum(
        (1 if r > 0 else -1) * COST[abs(r)] for i, r in enumerate(b) if i not in BASES
    )


def after(b, side, move):
    g = Game.position(b, side)
    g.step(move)
    return g.get_global_state()[0], g.get_legal_actions()


def test_single_world_matches_referee_including_remote_replies_and_recaptures():
    rng = Random(499)
    # Both sides have reserve movers away from the local cluster. A reply
    # can capture anywhere, but our recovery only retakes that same cell.
    for _ in range(120):
        b = board(
            {
                1: -12,
                58: 12,
                4: -3,
                55: 3,
                30: rng.randint(1, 10),
                25: -rng.randint(0, 10),
                36: rng.randint(1, 10),
                35: rng.randint(1, 10),
                26: -rng.randint(1, 10),
                29: -rng.randint(1, 10),
                34: rng.randint(1, 10),
                20: -rng.randint(1, 10),
            }
        )
        v = masked(b)
        guard = SimpleNamespace(
            possible=b, known={i: {-r} for i, r in enumerate(b) if r < 0}
        )
        actions = [
            a for a in Game.position(b, 0).get_legal_actions() if a[1] not in BASES
        ]
        actions = rng.sample(actions, min(4, len(actions))) + [(30, 25)]
        for m, (gain, local, full) in zip(
            actions, counterattacks(v, [b], actions, COST), strict=True
        ):
            first, replies = after(b, 0, m)
            assert gain == pytest.approx(balance(first) - balance(b))
            assert gain - local == pytest.approx(exchange(v, guard, [b], m, COST))
            scores = [balance(first)]
            for reply in replies:
                y = reply[1]
                if y in BASES or first[y] <= 0:
                    continue
                second, responses = after(first, 1, reply)
                options = [balance(second)]
                if second[y] < 0:
                    for a in responses:
                        if a[1] == y:
                            options.append(balance(after(second, 0, a)[0]))
                scores.append(max(options))
            assert gain - full == pytest.approx(min(scores) - balance(b))


def position(key, side):
    from junqi.envs.game import reconstruct

    data = json.loads(Path(__file__).with_name("counter_cases.json").read_text())[key]
    own = [0] * 30 + data["own"]
    events = data["events"]
    if side:

        def flip(i):
            return 59 - i if i >= 0 else i

        own.reverse()
        events = [
            [1 - p, flip(i), flip(j), result, flip(b), flip(r)]
            for p, i, j, result, r, b in events
        ]
    return reconstruct(own, side, events[0][0], events)


@pytest.mark.parametrize(
    "key,old,move",
    [
        ("escape", (32, 27), (30, 36)),
        ("leave", (35, 25), (32, 36)),
    ],
)
def test_cover_the_stationary_officer_across_masks_and_colours(key, old, move):
    from junqi.search.balanced import sample
    from junqi.search.evidence import ORIGINS, Evidence
    from scripts.safe_replay import alternate

    v = position(key, 0)
    assert v == position(key, 1)
    candidates = list(alternate(v, Random(829)))
    assert len({tuple(b) for b, _ in candidates}) >= 2
    assert all(other == v for _, other in candidates)
    ev = Evidence(v.history)
    worlds = list(
        sample(v, ev, [[1.0] * 12 for _ in ORIGINS], tag="exchange", count=16)
    )
    previous, escape = counterattacks(v.board, worlds, [old, move], COST)
    assert escape[2] < previous[2]
    assert escape[1] == 0


def test_039_policy_regressions_and_known_counterexample(tmp_path):
    from junqi.models.policy import load_actor
    from scripts.build_verified import build
    from scripts.check_draws import choose
    from scripts.safe_replay import invariant

    source = WEB / "tactic016.pt"
    if not source.exists():
        pytest.skip("optional 016 weights")
    material = WEB / "exchange037.json"
    path = tmp_path / "trial.pt"
    with pytest.raises(ValueError, match="counter"):
        build(source, path, counter=1)
    build(source, path, committed=True, material=material)
    base = load_actor(path)
    build(source, path, committed=True, material=material, counter=1)
    actor = load_actor(path)
    assert base.search.counter == 0 and actor.search.counter == 1
    for key, old, new in [
        ("escape", (32, 27), (30, 36)),
        ("leave", (35, 25), (32, 36)),
        # Two different moves with the same worst response can still
        # leave different secondary risks. Keep the failure reproducible.
        ("double", (43, 38), (32, 27)),
    ]:
        v = position(key, 1)
        assert choose(base, v) == old
        dist = invariant(actor, v, Random(311))
        assert v.actions[dist.index(max(dist))] == new
