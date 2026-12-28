"""Public replay, marginal calibration and colour symmetry for TACTIC-046."""

import json
from pathlib import Path
from random import Random

import pytest
import torch

from junqi.agents.inference import probabilities
from junqi.envs.game import bucket, reconstruct
from junqi.models.policy import load_actor
from junqi.search.balanced import weights
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard
from junqi.search.joint import LAYOUTS
from junqi.search.posterior import (
    domains,
    eligible,
    exposure,
    intact,
    layouts,
    load,
    update,
)
from scripts.build_verified import build
from scripts.posterior_examples import chunks
from scripts.posterior_games import half
from scripts.safe_replay import alternate
from scripts.teach_probe import best

WEB = Path(__file__).parents[1] / "junqi/web"
MANIFEST = WEB / "posterior046.json"
COEF = json.loads(MANIFEST.read_text())["weights"]


def case(side=0):
    r = json.loads(Path(__file__).with_name("posterior_case.json").read_text())
    own, events = [0] * 30 + r["own"], r["events"]
    if side:
        own = own[::-1]
        events = [
            [1 - p, 59 - i, 59 - j, k, 59 - b if b >= 0 else b, 59 - a if a >= 0 else a]
            for p, i, j, k, a, b in events
        ]
    return reconstruct(own, side, side, events)


def test_posterior_coverage_and_splits():
    rng = Random(46)
    for valid, allowed in [(False, range(8)), (True, [8])]:
        coverage = set()
        for _ in range(80):
            army = half(rng, valid)
            assert bucket(army) in allowed
            f = army.index(12)
            assert army.count(11) == 3
            coverage.add(sum(army[i] == 11 for i in (f - 5, f - 1, f + 1)))
        assert coverage == set(range(4))
    board = [-p for p in half(rng, True)[::-1]] + half(rng, False)
    for allowed in ([8], range(8)):
        with pytest.raises(ValueError, match="split"):
            list(chunks(iter([{"initial": board}]), allowed))
    for bad in (COEF[:-1], [float("nan")] * 16, [33] * 16):
        with pytest.raises(ValueError, match="coefficients"):
            load(bad)


def test_intact_shield_needs_an_entire_army_and_preserves_original_estimates():
    ev = Evidence([])
    assert intact(domains(ev))
    raw = [[1 / 12] * 12 for _ in range(25)]
    assert update(None, ev, raw, load(COEF)) is raw
    # Two officers use up ranks 8 and 9, so token 5 must consume a mine.
    ev.options[10] = ev.options[12] = frozenset({8, 9})
    ev.options[5] = frozenset({8, 9, 11})
    assert all(11 in ev.options[t] for t in (0, 2, 4, 6, 8))
    assert not intact(domains(ev))
    assert all(5 in LAYOUTS[k][1:] for k in layouts(domains(ev)))


def test_half_open_railway_and_uniform_marginals():
    v = case()
    assert case(1) == v
    assert exposure(v)[:3] == [(38, 15, 4), (38, 0, 0), (38, 28, 0)]
    ev = Evidence(v.history)
    assert not intact(domains(ev))
    assert eligible(v, Guard(v, ev), (5, 6))
    ids = layouts(domains(ev))
    assert len(ids) == 6
    pred = [[0.0] * 12 for _ in range(10)] + [[1 / 12] * 12 for _ in range(15)]
    rows = update(v, ev, pred, torch.zeros(16))
    assert rows[10:] == pred[10:] and rows[6][10] == pytest.approx(0.5)
    assert all(sum(row) == pytest.approx(1) for row in rows[:10])
    assert all(
        not p or rank in ev.options[i]
        for i, row in enumerate(rows[:10])
        for rank, p in enumerate(row, 1)
    )
    assert sum(row[10] for row in rows[:10]) == pytest.approx(3)
    assert sum(row[11] for row in rows[:10]) == pytest.approx(1)


def test_roundoff_and_replacement_do_not_depend_on_the_true_target(tmp_path):
    if not all((WEB / f).exists() for f in ("tactic016.pt", "replies045.json")):
        pytest.skip("optional 016 and 045 weights")
    source = WEB / "tactic016.pt"
    out = tmp_path / "actor.pt"
    with pytest.raises(ValueError, match="distilled"):
        build(source, out, posterior=MANIFEST)
    opts = {
        "committed": True,
        "material": WEB / "exchange037.json",
        "counter": 1,
        "extend": True,
        "advantage": WEB / "advantage045.json",
        "replies": WEB / "replies045.json",
    }
    build(source, out, **opts)
    base = load_actor(out)
    build(source, out, **opts, posterior=MANIFEST)
    actor = load_actor(out)
    v = case()
    ev = Evidence(v.history)
    pred = actor.search.distribution(ev, v.history).tolist()
    rows = update(v, ev, pred, actor.search.posterior)
    weights(ev, rows)
    assert rows[8][10] == pytest.approx(1) and rows[3][11] == pytest.approx(1)
    assert rows[6][10] > 0.6 > pred[6][10]
    assert best(v, probabilities(base, v)) == (5, 6)
    dist = probabilities(actor, v)
    assert best(v, dist) == (5, 25)
    seen = set()
    for board, other in alternate(v, Random(11)):
        seen.add(board[6] == -11)
        assert other == v and probabilities(actor, other) == dist
        if len(seen) == 2:
            break
    assert len(seen) == 2
