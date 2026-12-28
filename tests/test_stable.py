"""Keep quota rounding local to a policy and check a public engineer decision."""

import json
from collections import Counter
from pathlib import Path
from random import Random

import pytest
import torch

from junqi.envs.game import reconstruct
from junqi.models.informed import COUNTS
from junqi.models.policy import load_actor
from junqi.search import balanced, horizon
from junqi.search.clearance import reconsider
from junqi.search.evidence import ORIGINS, Evidence
from junqi.search.guard import Guard
from junqi.search.sampling import token_support
from junqi.web.service import BUNDLED
from scripts.build_verified import build
from scripts.engineer_pairs import compare, targets
from scripts.safe_replay import invariant
from scripts.teach_probe import best


def position(n=0):
    cases = json.loads(Path(__file__).with_name("stable_cases.json").read_text())
    case = cases[n]
    return reconstruct([0] * 30 + case["own"], 0, case["events"][0][0], case["events"])


def test_nearby_weights_preserve_support_and_integer_inventory():
    v = position()
    normal = Evidence(v.history)
    ev = Evidence(v.history, stable_sampling=True)
    support = token_support(ev)
    raw = [[0.00013] + [0.090897] * 11 for _ in ORIGINS]
    other = [[p + 1e-7 for p in row] for row in raw]
    original = balanced.weights(normal, raw)
    stable = balanced.weights(ev, raw)
    assert stable != original
    assert stable == balanced.weights(ev, other)
    assert original == balanced.weights(normal, raw)
    assert raw[0][0] == 0.00013
    for t, row in zip(ORIGINS, stable, strict=True):
        assert {r for r, p in enumerate(row, 1) if p} == support[t]
        if 1 in support[t]:
            assert row[0] == 1e-7
    draws = balanced.assignments(v, ev, raw)
    assert draws == balanced.assignments(v, ev, other)
    for ranks in draws:
        assert Counter(ranks) == Counter(dict(enumerate(COUNTS)))
        assert all(r in support[t] for r, t in zip(ranks, ORIGINS, strict=True))
    for invalid in [1.00001, -1e-8, float("nan")]:
        raw[0][0] = invalid
        with pytest.raises(ValueError, match="probability"):
            balanced.weights(ev, raw)


def test_engineer_needs_posterior_and_safety(monkeypatch):
    v = position()
    ev = Evidence(v.history)
    guard = Guard(v, ev)
    officer = (44, 9)
    engineer = (33, 9)
    assert officer in targets(v) and v.board[44] == 9 and v.board[33] == 1
    dist = [float(m == officer) for m in v.actions]
    rows = [[0.0] * 12 for _ in ORIGINS]

    def check():
        return reconsider(v, guard, ev, None, rows, None, dist)

    rows[9][10] = 0.49
    assert check() is dist
    rows[9][10] = 0.5
    assert best(v, check()) == engineer
    assert best(v, dist) == officer
    monkeypatch.setattr(horizon, "permit", lambda *_: False)
    assert check() is dist
    monkeypatch.setattr(horizon, "permit", lambda *_: True)
    dist[v.actions.index(engineer)] = 1.0
    assert check() is dist


def test_strict_switches(tmp_path):
    payload = torch.load(BUNDLED["TACTIC-010"], map_location="cpu", weights_only=True)
    out = tmp_path / "bad.pt"
    for key, reason in [
        ("stable050", "requires 048"),
        ("engineer050", "requires stable"),
    ]:
        for value in (True, 1, "no"):
            torch.save({**payload, key: value}, out)
            with pytest.raises(ValueError, match=reason):
                load_actor(out)
    if "TACTIC-016" in BUNDLED:
        for kw in [{"stable": True}, {"engineer": True}]:
            with pytest.raises(ValueError, match="requires"):
                build(BUNDLED["TACTIC-016"], out, **kw)


def test_real_commander_and_engineer_on_alternate_armies():
    d = Path(__file__).parents[1] / "experiments"
    paths = [d / name for name in ("049.pt", "050.pt", "050E.pt")]
    if not all(path.exists() for path in paths):
        pytest.skip("optional 049 and 050 weights")
    torch.set_num_threads(1)
    legacy, base, candidate = map(load_actor, paths)
    assert not legacy.search.stable_sampling
    assert base.search.stable_sampling and not base.search.engineer
    assert candidate.search.stable_sampling and candidate.search.engineer
    old, new, mine = compare(position(), base, candidate)
    assert (old, new) == ((44, 9), (33, 9)) and mine >= 0.5
    v = position(1)
    for actor in (base, candidate):
        assert best(v, invariant(actor, v, Random(60503))) == (40, 5)
    assert compare(v, base, candidate) is None


def test_masked_prefix_export_samples_each_quarter(tmp_path):
    from junqi._engine import Game

    from junqi.envs.game import deal
    from junqi.training.branches import decision
    from junqi.training.storage import append
    from scripts.sampling_replay import freeze, observe

    path = tmp_path / "pairs.jsonl"
    rng = Random(113)
    initial = deal(rng, "test", "random", "random")
    rows = []
    for first in (0, 1, 0, 1):
        game = Game(initial, first)
        events = [game.step(rng.choice(game.get_legal_actions())) for _ in range(12)]
        rows.append({"initial": initial, "first": first, "events": events})
    append(path, rows)
    samples = list(freeze([path], 2))
    assert sorted(len(r["events"]) // 3 for r in samples) == [0, 1, 2, 3]
    for r, s in zip(rows, samples, strict=True):
        assert set(s) == {"own", "first", "events"} and len(s["own"]) == 30
        assert all(len(e) == 6 for e in s["events"])
        assert observe(s) == decision(r, len(s["events"]))
        with pytest.raises(ValueError, match="private half-board"):
            observe({**s, "initial": initial})
    append(path, rows[:1])
    with pytest.raises(ValueError, match="incomplete"):
        list(freeze([path], 2))
