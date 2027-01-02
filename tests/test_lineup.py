"""Private deployment, paired supervision, predictable squares and rotating seats."""

import json
from pathlib import Path
from random import Random

import numpy as np
import pytest
from junqi._engine import Game, formation

from junqi.envs.game import bucket, reconstruct, rotate
from junqi.formation_pool import draw
from junqi.models import lineup
from scripts import lineup_balance as balance
from scripts import lineup_fit as fit
from scripts import lineup_freeze as freeze
from scripts import lineup_match as match
from scripts import lineup_report as report
from scripts import reexposure_games as games
from scripts.branch_audit import unchanged

CONFIG = Path(__file__).parents[1] / "configs"


@pytest.fixture
def policy():
    return lineup.Sampler.load(CONFIG)


def test_frozen_policy_repeats_only_with_explicit_seed(policy):
    rng = Random(4)
    options = [draw(rng.choice(policy.arms), "dev", rng) for _ in range(24)]
    h = policy.sample(rng=Random(4))
    assert h == max(options, key=policy.model)
    assert bucket(h) == 8 and h == policy.sample(rng=Random(4))
    assert bucket(policy.sample("test", rng=rng)) == 9
    assert len({tuple(policy.sample(rng=rng)) for _ in range(12)}) == 12
    assert (
        freeze.export(policy.model.base, policy.model)
        == (CONFIG / "lineup177.json").read_text()
    )


def test_score_cannot_take_private_opponent_or_illegal_deployment(policy):
    b = formation(3, 9)
    for bad in (b, b[:30], b[30:] + [0], b[30:-1], [-13] * 30, [0] * 30, [True] * 30):
        with pytest.raises(ValueError):
            policy.model(bad)
    h = b[30:]
    h[6], h[0] = h[0], 0
    with pytest.raises(ValueError):
        policy.model(h)


@pytest.mark.parametrize("mode,width", [(False, 180), (True, 370)])
def test_mirror_is_exact_and_own_flag_changes_local_features(mode, width):
    rng = Random(177)
    score = lineup.Score(mode, tuple(rng.randrange(-30, 31) for _ in range(width)))
    halves = [formation(i, 0)[30:] for i in range(32)]
    for h in halves:
        x = lineup.encode(h, mode)
        assert len(x) == width
        assert x == lineup.encode(lineup.mirror(h), mode)
    assert len(set(map(score, halves))) > 1
    assert match.pick(score, halves) == lineup.select(score, halves)
    assert lineup.select(score, [halves[0], lineup.mirror(halves[0])]) == 0


def test_prices_respect_file_symmetry_and_only_own_locations(policy):
    m = policy.model
    assert [i for row in m.cost for i, w in enumerate(row) if w] == [7]
    for h in next(match.slates(5, 1, "test")):
        assert m(h) == m(lineup.mirror(h))
        assert m.base(h) - m(h) == (m.cost[1][7] if h[7] == 10 else 0)
    bad = [list(row) for row in m.cost]
    bad[1][9] = 1
    with pytest.raises(ValueError, match="asymmetric"):
        lineup.Balanced(m.base, tuple(map(tuple, bad)))


def test_concentrated_square_costs_more_than_a_rare_one():
    x = np.zeros((4, 2, 30), int)
    x[:, 0, 7] = 10
    x[0, 1, 5] = 10
    scores = np.tile([100000, 0], (4, 1))
    zero, cost = balance.prices(x, scores)
    assert not any(zero)
    assert cost[7] > 0 and cost[5] == cost[9] == 0
    with pytest.raises(ValueError, match="dimensions"):
        balance.prices(x[:1], scores)


def test_no_extra_candidates_from_other_split_or_mirrored_history():
    slates = list(match.slates(6, 2, "test"))
    match.check(slates, set())
    key = match.identity(lineup.mirror(slates[0][-1]))
    with pytest.raises(ValueError, match="overlap"):
        match.check(slates, {key})
    slates[0][-1] = next(match.slates(7, 1, "dev"))[0]
    with pytest.raises(ValueError, match="candidate"):
        match.check(slates, set())


def test_pair_requires_identical_setup_and_reversed_initiative(monkeypatch):
    b = formation(1, 0)
    z = [{"board": b, "group": "164", "first": s, "score": 1 - 0.5 * s} for s in (0, 1)]
    monkeypatch.setattr(games, "stream", lambda _: iter(z))
    row = list(fit.source(["a"], ["164"]))
    assert row == [("164", b[30:], games.flip(b)[30:], 0.25)]
    x, y = fit.data(row, True)
    opp, rev = fit.data([("164", row[0][2], row[0][1], -0.25)], True)
    np.testing.assert_array_equal(x, -opp)
    np.testing.assert_array_equal(fit.ridge(x, y, 16), fit.ridge(opp, rev, 16))
    z[1]["first"] = 0
    with pytest.raises(ValueError, match="initiative"):
        list(fit.source(["a"], ["164"]))
    z[1].update(first=1, board=formation(3, 0))
    with pytest.raises(ValueError, match="initiative"):
        list(fit.source(["a"], ["164"]))
    z.pop()
    with pytest.raises(ValueError, match="shorter"):
        list(fit.source(["a"], ["164"]))


def test_no_out_of_sample_training_or_invalid_weights(tmp_path):
    assert set(fit.TRAIN).isdisjoint((*fit.PAST, *games.CAMP, *games.LINEUP))
    with pytest.raises(ValueError, match="training batches"):
        fit.fit([(match.GROUP, None, None, 1.0)])
    with pytest.raises(ValueError, match="model"):
        lineup.Score(False, (False,) * 180)
    path = tmp_path / "weights"
    path.write_text(
        json.dumps(
            {"train": fit.PAST, "penalty": 4, "extended": False, "weights": [0] * 180}
        )
    )
    with pytest.raises(ValueError, match="unexpected"):
        fit.load(path)


def test_selection_does_not_see_opponent_or_initiative(policy, monkeypatch):
    options = next(match.slates(9, 1, "test"))
    called = []

    def score(h):
        assert h in options or lineup.mirror(h) in options
        called.append(tuple(h))
        return policy.model(h)

    def controls(seed):
        assert len(called) == 2 * match.WIDTH
        for i in range(4):
            b = formation(1, seed)[:30] + (
                options[0] if i >= 2 else formation(3, 0)[30:]
            )
            yield match.GROUP, i + 1, b, i % 2

    monkeypatch.setattr(match, "COUNT", 1)
    monkeypatch.setattr(match, "slates", lambda *_: iter([options]))
    monkeypatch.setattr(games, "schedule", lambda _: iter(()))
    for seed in (3, 9):
        called.clear()
        monkeypatch.setattr(games, "jobs", lambda _, s=seed: controls(s))
        jobs = list(match.jobs(score))
        assert jobs[0][2] == jobs[1][2]
        assert jobs[0][2][30:] == max(options, key=policy.model)
        assert jobs[0][3:] == (0,) and jobs[1][3:] == (1,)


@pytest.mark.parametrize("f", [0, 1])
def test_real_game_and_hidden_substitutions_preserve_move_and_plan(
    policy, monkeypatch, f
):
    class Player:
        def step(self, own, side, first, h, pending=None):
            assert all(0 <= r <= 12 for r in own)
            v = reconstruct(own, side, first, h)
            assert all(r >= 0 or r in (-12, -13) for r in v.board)
            return rotate(v.actions[0], side), len(h)

    player = Player()
    own = policy.sample("test", rng=Random(17))
    board = formation(4, 7)[:30] + own
    line, score, *_ = games.verified(board, f, lambda: (player, player))

    def seats(v, first, h):
        seen = 0
        for n in range(30):
            b = formation(3, n)[:30] + own
            try:
                inputs = list(unchanged(v, b, first, h))
            except ValueError:
                continue
            seen += 1
            assert len(inputs) == 2
            if seen == 1:
                yield from inputs
        assert seen > 1

    monkeypatch.setattr(report.audit, "test_views", seats)
    g = {"board": board, "first": f, "events": line, "score": score}
    report.verify_first(player, g)
    monkeypatch.setattr(report.camp, "triggers", lambda *_: iter(()))
    counts = report.inspect(None, g)
    assert counts["front"] == own[:5].count(1)
    assert counts["support"] == own[5:10].count(10)
    assert counts["any_active_low"] == int(counts["active_low"] > 0)
    env = Game(board, f)
    for event in line:
        env.step(tuple(event[1:3]))
    winner, why = env.result()
    assert counts[why + str(winner)] == 1
    g["score"] = 1.0 if score == 0 else 0.0
    with pytest.raises(ValueError, match="incorrect result"):
        report.inspect(None, g)


def test_complete_blocks_share_only_the_opponent_and_the_actual_reused_games(
    monkeypatch,
):
    monkeypatch.setattr(match, "COUNT", 1)

    def pair(seed, start):
        return [
            {
                "board": formation(seed, 9),
                "first": i,
                "events": [],
                "group": match.GROUP,
                "game": start + i,
                "score": 1.0,
            }
            for i in (0, 1)
        ]

    controls = pair(1, 1) + pair(2, 3)
    picked = pair(3, 1)
    change = pair(4, 1)
    for i, first, g in report.join(controls, picked, []):
        assert i == 0 and g["pick"] is g["balanced"] is picked[first]
    for i, first, g in report.join(controls, picked, change):
        assert i == 0 and g["balanced"] is change[first]
    for wrong in (change[:1], change + change, pair(4, 3)):
        with pytest.raises(ValueError, match="unmatched"):
            list(report.join(controls, picked, wrong))
    with pytest.raises(ValueError, match="incomplete"):
        list(report.join(controls, picked[:1], []))
    with pytest.raises(ValueError, match="misaligned"):
        list(report.join(controls, picked[::-1], []))
    change[0]["board"] = formation(4, 11)
    with pytest.raises(ValueError, match="opponent"):
        list(report.join(controls, picked, change))
    change[0].update(board=controls[0]["board"], score=0.0)
    with pytest.raises(ValueError, match="identical"):
        list(report.join(controls, picked, change))


def test_cannot_skip_missing_replay_or_forge_selected_half(tmp_path):
    b = formation(10, 11)
    path = tmp_path / "game"
    path.write_text("")
    job = (match.GROUP, 1, b, 0)
    with pytest.raises(ValueError, match="shorter"):
        list(match.read(path, [job]))
    row = {
        "board": formation(8, 11),
        "group": match.GROUP,
        "first": 0,
        "game": 1,
        "events": [],
        "score": 0.5,
    }
    path.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="wrong selected"):
        list(match.read(path, [job]))
    row["board"] = b
    path.write_text(json.dumps(row))
    with pytest.raises(ValueError):
        list(match.read(path, [job]))


def test_opponent_strength_cancels_between_same_rival_deployments(policy):
    a, b, r1, r2 = next(match.slates(14, 1, "test"))[:4]
    for rival in (r1, r2):
        x, _ = fit.data([("g", a, rival, 0.25), ("g", b, rival, -0.25)], True)
        score = x @ np.array(policy.model.base.weights)
        assert score[1] - score[0] == policy.model.base(b) - policy.model.base(a)
        stat = fit.predict(
            policy.model.base, [("g", a, rival, 0.25), ("g", b, rival, -0.25)]
        )
        assert stat["gain"] == (
            -0.5 if policy.model.base(b) > policy.model.base(a) else 0.0
        )


@pytest.mark.parametrize("rank", [7, 8, 9])
def test_unused_headquarters_swap_changes_only_one_officer_pair(policy, rank):
    from scripts.lineup_release import release

    h = next(a for a in next(match.slates(51, 1, "test")) if a[54 - a.index(12)] <= 5)
    q = 54 - h.index(12)
    assert release(policy.model.base, h) is None
    i = h.index(rank)
    h[q], h[i] = h[i], h[q]
    before = h.copy()
    revised = release(policy.model.base, h)
    assert h == before
    assert sorted(revised) == sorted(h) and 2 <= revised[q] <= 4
    assert sum(a != b for a, b in zip(revised, h, strict=True)) == 2
    assert release(policy.model.base, lineup.mirror(h)) == lineup.mirror(revised)
    # Even a constant model's tie-breaking must not prefer a physical side.
    tied = lineup.Score(False, (0,) * 180)
    assert release(tied, lineup.mirror(h)) == lineup.mirror(release(tied, h))


def test_fixed_opponent_wins_and_draws_are_not_extra_references():
    x = np.array([-0.5, 0.5, 0.0, -0.25])
    y = np.array([0.1, 0.12, 0.1, -0.3])
    r = fit.stats(x, y)
    assert r["pick"] == 1 and r["gain"] == 1.0 and r["against_p4"] == 0.25
    with pytest.raises(ValueError, match="blocks"):
        fit.stats(x[:3], y[:3])


def test_only_the_deployed_officer_can_get_credit_for_flag():
    from scripts.lineup_release import officer

    path = [
        [0, 44, 39, 1],
        [1, 34, 39, 2],
        [0, 39, 9, 1],
        [1, 22, 23, 0],
        [0, 9, 4, 0],
        [1, 23, 29, 0],
        [0, 4, 3, 4],
    ]
    assert list(officer(44, path))[-1] == (7, 4, 3, 4)
    assert not list(officer(41, path))
    for s, i, j, c in [(1, 34, 39, 1), (1, 34, 39, 3), (0, 39, 9, 2), (0, 39, 9, 3)]:
        line = [path[0], [s, i, j, c], *path[2:]]
        assert list(officer(44, line))[-1] == (2, i, j, c)


def test_estimated_gain_uses_no_opponent_and_excludes_the_diversity_price(policy):
    a, b = next(match.slates(90, 1, "test"))[:2]

    def rows(seed):
        g = {
            name: {"board": formation(3, seed)[:30] + h}
            for name, h in zip(report.METHODS, [a, a, b, b], strict=True)
        }
        return [(0, 0, g), (0, 1, g)]

    score = policy.model.base
    result = report.forecast(rows(1), score)
    assert result == report.forecast(rows(22), score)
    assert result["p4"] == 0
    assert (
        result["pick"]
        == result["balanced"]
        == round(100 * (score(b) - score(a)) / fit.SCALE, 4)
    )
