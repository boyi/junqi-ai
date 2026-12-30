"""Synthetic #247. The fixture contains no opposing setup."""

import json
from dataclasses import replace
from pathlib import Path
from random import Random

import pytest
import torch

from deploy.duel_link import LINK, STYLE, linked
from junqi.agents.inference import probabilities
from junqi.envs.game import reconstruct, rotate
from junqi.search.conversion import (
    ConversionPlayer,
    Estimate,
    candidates,
    forecasts,
    pick,
    refine,
)
from junqi.search.evidence import ORIGINS, Evidence
from junqi.search.sampling import Sampler, opening
from junqi.search.tree import Simulation

BASE = Path(__file__).parents[1] / "experiments" / "061.pt"
OLD = (11, 17)
TAKE = (34, 54)


def case():
    data = json.loads(Path(__file__).with_name("conversion_case.json").read_text())
    return reconstruct([0] * 30 + data["own"], 0, data["first"], data["events"])


def armies(v):
    ev = Evidence(v.history)
    sampler = Sampler(ev, [[1.0] * 12 for _ in ORIGINS])
    for rank, mines in [(3, (0, 2, 6)), (8, (0, 2, 6)), (3, (0, 2, 3))]:
        fixed = {ev.at[54]: rank, **{ev.at[i]: 11 for i in mines}}
        b = opening(v)
        for j, r in sampler.draw(Random(8025), fixed=fixed).items():
            b[j] = -r
        yield b


def test_same_information_allows_both_failure_and_surviving_reserves():
    v = case()
    _, options = candidates(v, OLD)
    assert TAKE in options and v.board[54] == -13
    outcomes = []
    for b in armies(v):
        s = Simulation(b, v.history)
        assert s.decision() == v
        s.move(TAKE)
        outcomes.append((s.prefix[-1][3], s.game.result()))
    assert outcomes == [(1, (0, "blocked")), (2, None), (1, None)]


def test_only_quiet_incumbents_and_private_views():
    v = case()
    assert candidates(v, TAKE) is None
    with pytest.raises(ValueError, match="illegal"):
        candidates(v, (11, 11))
    b = list(v.board)
    b[54] = -3
    with pytest.raises(ValueError, match="unmasked"):
        candidates(replace(v, board=tuple(b)), OLD)


def test_both_batches_must_agree():
    a = Estimate(TAKE, 16, 0, 1.0, 1.0)
    assert pick(OLD, [(a, a)]) == TAKE
    assert pick(OLD, [(a, a)], True) == OLD
    assert pick(OLD, [(a, a._replace(old_score=0.5))], True) == TAKE
    assert pick(OLD, [(a, a._replace(blocked=14))]) == OLD
    assert pick(OLD, [(a, a._replace(blocked=15, new_score=15 / 16))]) == OLD
    assert pick(OLD, []) == OLD
    miss = a._replace(blocked=15, failed=1)
    assert pick(OLD, [(miss, a)]) == TAKE
    assert pick(OLD, [(miss, a)], cautious=True) == OLD
    assert pick(OLD, [(a, miss._replace(failed=0))], cautious=True) == TAKE
    with pytest.raises(ValueError, match="mismatched"):
        pick(OLD, [(a, a._replace(move=(48, 54)))])


@pytest.mark.skipif(not BASE.is_file(), reason="requires local 061 checkpoint")
def test_conversion_has_one_action_and_is_rotation_invariant():
    torch.set_num_threads(1)
    player = ConversionPlayer(BASE)
    v = case()
    prior = probabilities(player.actor, v)
    assert v.actions[prior.index(max(prior))] == OLD
    proposed = refine(player.actor, v, prior)
    assert proposed[v.actions.index(TAKE)] == 1 and sum(proposed) == 1
    assert refine(player.actor, v, prior, True) == prior
    assert refine(player.actor, v, prior, cautious=True) == proposed
    for b in armies(v):
        u = Simulation(b, v.history).decision()
        assert probabilities(player.actor, u) == prior
        assert refine(player.actor, u, prior) == proposed
    events = [[*e[:4], *e[5:]] for e in v.history]
    first = v.history[0][0]
    assert player.choose(opening(v), 0, first, events) == TAKE
    other = [
        [
            1 - p,
            *rotate((i, j), 1),
            k,
            59 - y if y >= 0 else -1,
            59 - x if x >= 0 else -1,
        ]
        for p, i, j, k, x, y in events
    ]
    assert player.choose(opening(v)[::-1], 1, 1 - first, other) == rotate(TAKE, 1)


def test_failed_quota_fit_preserves_base(monkeypatch):
    def fail(*args):
        raise ArithmeticError

    monkeypatch.setattr("junqi.search.conversion.arms", fail)

    class Actor:
        search = None

    assert forecasts(Actor(), case(), OLD) == []


def test_static_entry_preserves_game_and_requires_a_guest_path():
    page = (Path(__file__).parents[1] / "junqi" / "web" / "index.html").read_text()
    new = linked(page, page)
    assert new.replace(STYLE, "").replace(LINK, "") == page
    assert new.count('href="./duel.html"') == 1
    with pytest.raises(ValueError, match="already linked"):
        linked(new, page)
    with pytest.raises(ValueError, match="voluntary"):
        linked(page, page.replace('id="guest"', ""))
