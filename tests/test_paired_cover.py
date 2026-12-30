import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from junqi.agents.inference import neural_prior, probabilities
from junqi.envs.game import reconstruct
from junqi.models.policy import load_actor
from junqi.search.paired_reply import FEATURES, Pair, Route
from scripts.afterstate_pairs import load
from scripts.mine_flip import worlds
from scripts.paired_cover import Cover, cover
from scripts.teach_probe import best


def route(dest=11, **kw):
    return Route(
        ((0, 1, 2, 0, -1, -1), (1, 5, dest, 0, -1, -1)),
        tuple(float(kw.get(k, 0)) for k in FEATURES),
    )


def test_break_even_only_when_contested_replies_also_deny_access():
    m = (17, 11)
    denial = Pair(route(win_contact=1), route())
    trade = Pair(route(), route(probe_possible=1, win_contact=1))
    neutral = Pair(route(), route())
    cases = [denial, neutral, trade, trade]
    assert not cover(m, cases)
    cases[-1] = Pair(route(), route(probe_possible=1))
    assert cover(m, cases) and cover(m, cases[::-1])
    assert not cover((17, 10), cases)
    for other in (
        route(10),
        route(probe_possible=1),
        route(end=1, points=1),
        replace(route(), trace=()),
    ):
        assert not cover(m, [denial, Pair(route(), other), *cases[2:]])
    assert not cover(
        m,
        [neutral, neutral, trade, Pair(route(win_contact=1), route(probe_possible=1))],
    )
    with pytest.raises(ValueError):
        cover(m, cases[:-1])


@pytest.mark.parametrize(
    ("file", "key", "hold"),
    [("camp", 247, True), ("paired", 362, False), ("paired", 481, False)],
)
def test_play_camp_without_losing_valid_openings(file, key, hold):
    root = Path(__file__).parents[1] / "experiments"
    if not (root / "088.pt").is_file():
        pytest.skip("requires frozen paired scorer")
    torch.set_num_threads(1)
    data = json.loads(Path(__file__).with_name(file + "_cases.json").read_text())[
        str(key)
    ]
    v = reconstruct([0] * 30 + data["own"], 0, data["first"], data["events"])
    a = load_actor(root / "088.pt")
    old = best(v, probabilities(load_actor(root / "061.pt"), v))
    d = a.search.review(a, v, old, neural_prior(a, v))
    assert d.action() and d.action() != old
    a.search = Cover(load(root / "088.pt"))
    r = a.search.review(a, v, old, neural_prior(a, v))
    assert r == replace(d, interrupt=hold)
    dist = probabilities(a, v)
    assert best(v, dist) == (old if hold else d.action())
    changed = list(worlds(v, d.parent.proposal.target, 88723))
    assert len(changed) == 2
    for _, u in changed:
        assert u == v
        assert a.search.review(a, u, old, neural_prior(a, u)) == r
        assert probabilities(a, u) == dist
