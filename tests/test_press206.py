"""Proof bounds, complete assignments and replay across seats."""

from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from junqi._engine import Game

from junqi import challenge191
from junqi.envs.game import private_setup
from junqi.search import press206 as p
from junqi.search import tempo205
from junqi.search.census206 import Census, take
from junqi.search.evidence import Evidence
from junqi.search.sampling import opening
from scripts import certificate204, partition_check, strata206, study205
from scripts.branch_audit import unchanged
from scripts.breakthrough_audit import formations
from scripts.fresh198 import games, player
from scripts.save_worlds import Prefix

ROOT = Path(__file__).resolve().parents[1]
OLD = (34, 31)
HIT = (34, 29)


@pytest.fixture(scope="module")
def base():
    if not all((ROOT / name).is_file() for name in challenge191.FILES):
        pytest.skip("requires the frozen weights")
    torch.set_num_threads(1)
    return player()


@pytest.mark.parametrize(
    "n,total,live", [(2, 16710, 12), (12, 16710, 12), (23, 76986, 47)]
)
def test_inventory_matches_independent_matching_and_unranking(n, total, live):
    c, f, h = strata206.strata(n)
    assert len(c.counts) == live
    assert c.total == total == Census(c.view, ()).total
    assert set(c.counts) == {
        tuple(-b[i] for i in c.cells) for _, b in formations(c.view)
    }
    marginal = Counter()
    for key, w in c.counts.items():
        marginal[key[-1],] += w
        samples = set()
        for i in {0, w // 2, w - 1}:
            army = c.army(key, i)
            assert len(list(unchanged(c.view, army, f, h))) == 2
            samples.add(tuple(army))
        assert len(samples) == 3
    assert marginal == Census(c.view, [29]).counts
    assert (7, 7) not in c.counts
    with pytest.raises(ValueError):
        c.army(key, w)
    with pytest.raises(ValueError):
        c.army(key, -1)
    with pytest.raises(ValueError):
        Census(c.view, [29, 29])
    with pytest.raises(ValueError):
        Census(c.view, [34])


def test_census_count_by_distinct_openings_and_rank_strata():
    _, _, _, v = strata206.example(12)
    c = Census(v, [29])
    # Independent recurrence, assigning whole
    # ranks to compatible sets of tokens rather than tokens to ranks.
    from functools import lru_cache
    from itertools import combinations

    from junqi.models.informed import COUNTS

    e = Evidence(v.history)
    order = sorted(
        range(1, 13), key=lambda r: sum(r in opts for opts in e.options.values())
    )

    @lru_cache(None)
    def ways(i, left):
        if not left:
            return 1
        r = order[i]
        possible = [t for t in left if r in e.options[t]]
        return sum(
            ways(i + 1, left.difference(combo))
            for combo in combinations(possible, COUNTS[r])
        )

    assert ways(0, frozenset(e.options)) == c.total
    with pytest.raises(ValueError):
        take((0,), 0)


@pytest.mark.parametrize("n", [2, 12])
def test_three_turn_loss_of_every_short_safe_defence_and_opportunity(n):
    _b, _f, _h, v = strata206.example(n)
    s = partition_check.position(v)
    legal = [m for m in v.actions if partition_check.safe(s, m)]
    assert len(legal) == 5 and OLD in legal
    for m in legal:
        totals = Counter()
        certificate204.loss(s, m, [(29, 54), (54, 53), (53, 58)], totals)
        assert totals
        if m == OLD:
            assert totals == Counter({4: 48})
    assert p.choose(v, OLD) == p.Offer(HIT, 13740, 16710, True)
    assert p.choose(v, OLD, allow_race=False) is None
    assert p.choose(v, OLD, budget=1) is None
    assert not partition_check.safe(s, HIT)
    s.known[29] = frozenset(r for r in s.known[29] if p.combat(s.board[34], r) == 1)
    totals = Counter()
    certificate204.hold(s, HIT, 3, totals)
    assert totals[3] > 0 and totals[2] > 0


def test_pressure_works_on_both_combat_outcomes():
    _, _, _, v = strata206.example(23)
    m = (11, 7)
    offer = p.choose(v, m)
    assert not offer.conditional and offer.move == HIT
    assert offer.total == 76986 and 2 * offer.favorable > offer.total
    assert p.choose(v, m, allow_pressure=False) is None
    s = partition_check.position(v)
    totals = Counter()
    certificate204.hold(s, HIT, 3, totals)
    assert totals[3] > 0 and totals[2] > 0


@pytest.mark.parametrize("n", [2, 12, 23])
def test_same_offer_for_every_live_assignment_seat_and_reflection(n):
    c, f, h = strata206.strata(n)
    old = strata206.CASES[n][1][0]
    r = p.choose(c.view, old)
    assert p.choose(p.mirror(c.view), p.action(old)) == replace(
        r, move=p.action(r.move)
    )
    for pair, w in c.counts.items():
        army = c.army(pair, w // 2)
        for args in unchanged(c.view, army, f, h):
            assert p.choose(p.reconstruct(*args), old) == r


def test_unknown_is_not_failure_or_success(monkeypatch):
    _, _, _, v = strata206.example(12)
    original = p.coverage_status
    monkeypatch.setattr(
        p,
        "coverage_status",
        lambda b, r, q, m, n, k: None if n == 1 else original(b, r, q, m, n, k),
    )
    assert p.choose(v, OLD) is None
    monkeypatch.setattr(
        p,
        "coverage_status",
        lambda b, r, q, m, n, k: None if n == 3 else original(b, r, q, m, n, k),
    )
    assert p.choose(v, OLD) is None
    monkeypatch.setattr(p, "coverage_status", original)
    loss = p.extended_defence
    monkeypatch.setattr(
        p,
        "extended_defence",
        lambda b, r, q, m, *args: m == OLD and loss(b, r, q, m, *args),
    )
    assert p.choose(v, OLD) is None


def test_unmasked_views_and_unrelated_commitments_are_rejected():
    _, _, _, v = strata206.example(12)
    b = list(v.board)
    b[29] = -7
    bad = replace(v, board=tuple(b))
    with pytest.raises(ValueError, match="unmasked"):
        p.choose(bad, OLD)
    with pytest.raises(ValueError, match="unmasked"):
        Census(bad, [29])
    with pytest.raises(ValueError):
        p.choose(v, (3, 3))
    state = p.State()
    cover = p.mine_guard.Pending(state, v, OLD, 2)
    assert p.replaceable(cover, state) is None
    assert p.replaceable(replace(cover, depth=1, token=0), state) is None
    assert p.replaceable(replace(cover, depth=1), state) == (state, False)
    assert p.replaceable(object(), state) is None
    assert p.replaceable(state, p.State(base=object())) is None
    assert p.replaceable(state, cover) is None


@pytest.mark.parametrize("n", [2, 12, 23])
def test_actual_policy_and_followup_in_both_seats(base, n):
    b, f, h, v = strata206.example(n)

    def make():
        return Prefix(p.Player(tempo205.Player(base)), h[:125], 0), Prefix(
            base, h[:125], 1
        )

    line, y, *_ = games.verified(b, f, make)
    assert line[: len(h)] == h and tuple(line[len(h)][1:3]) == HIT
    assert (len(line), y) == {2: (131, 0), 12: (142, 1), 23: (177, 0)}[n]
    assert line[len(h)][3] == (1 if n == 12 else 3)
    assert opening(v) == private_setup(b, 0)


def test_guarded_followup_needs_the_correct_history(base):
    b, f, h, _v = strata206.example(12)
    own = private_setup(b, 0)
    bot = p.Player(tempo205.Player(base))
    state = None
    for k in range(125, 130, 2):
        m, state = bot.step(own, 0, f, h[:k], state)
    assert m == HIT and isinstance(state, p.OnCapture)
    with pytest.raises(ValueError, match="different defence history"):
        bot.step(own, 0, f, h, state)


def test_same_public_history_can_trade_or_win():
    c, f, h = strata206.strata(12)
    outcomes = Counter()
    for key in c.counts:
        g = Game(c.army(key, 0), f)
        for e in h:
            assert g.step(tuple(e[1:3])) == e
        outcomes[g.step(HIT)[3]] += 1
    assert outcomes == Counter({1: 9, 3: 3})


def test_report_distinguishes_191_from_the_numeric_205_score(
    base, tmp_path, monkeypatch
):
    import json

    from scripts import blind206

    job = list(study205.schedule())[56]
    row = blind206.run(job)
    assert row["branches"]["base"] == 0.0
    assert row["branches"]["both"]["score"] == 1
    out = tmp_path / "one"
    out.write_text(json.dumps(row))
    monkeypatch.setattr(blind206, "schedule", lambda: [job])
    live, stats, pairs = blind206.report(out)
    assert live == 1 and stats["vacant"] == Counter({0: 1}) and pairs[(0, 1, 1)] == 1
    row["branches"]["base"] = 1
    out.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="wrong 205 score"):
        blind206.report(out)


def test_unsafe_trade_or_pure_bomb_cannot_replace_a_quiet_move():
    import json

    from scripts import fresh202, fresh205

    # Pick two archived cases by regenerating their starting layouts.
    # The actor never inspects the opponent's half.
    for row in json.loads((ROOT / "tests/decline206.json").read_text()):
        i = row["index"]
        _, b, f = list(fresh202.openings(fresh205.SEEDS[i // 72]))[i % 72]
        h = row["events"]
        g = Game(b, f)
        for event in h:
            assert g.step(tuple(event[1:3])) == event
        v = study205.view(b, f, h)
        old = tuple(row["old"])
        assert p.options(v, old)[0] == tuple(row["experiment"])
        assert p.choose(v, old) is None
