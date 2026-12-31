"""Do not train a regulator on test outcomes or let it react twice."""

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from junqi.envs.game import reconstruct
from junqi.search import rail_gain as gain
from scripts import intent_value as study


def test_training_center_constant_column_and_serialization():
    x = [[1, 3], [2, 3], [3, 3]]
    y = [-1, 0, 1]
    model = gain.fit(x, y, False)
    assert model.delta([2, 9]) == 0
    assert model.delta([3, 3]) == pytest.approx(2 / 3)
    assert model.delta([1, 3]) == pytest.approx(-2 / 3)
    assert gain.Value(**json.loads(json.dumps(study.asdict(model)))).delta(
        [3, 3]
    ) == model.delta([3, 3])
    with pytest.raises(ValueError):
        model.delta([1])
    with pytest.raises(ValueError):
        model.delta([1, np.nan])
    with pytest.raises(ValueError):
        gain.fit(x, [0, 1, 2], False)


def test_only_visible_features_decide_and_one_offer_per_game(monkeypatch):
    d = json.loads(Path(__file__).with_name("rail_views.json").read_text())[0]
    v = reconstruct([0] * 30 + d["own"], 0, d["first"], d["history"])
    m = tuple(d["old"])
    actor = SimpleNamespace(
        search=SimpleNamespace(distribution=lambda e, h: torch.ones(25, 12))
    )
    monkeypatch.setattr(gain, "neural_prior", lambda actor, v: [1.0] * len(v.actions))
    monkeypatch.setattr(gain.rail, "pick", lambda actor, v, pool: min(pool))
    calls = []

    def read(actor, v, k):
        calls.append(k)
        return gain.intent.Reading(k, 0.1, (6, 2), (0, 1), 16)

    monkeypatch.setattr(gain.intent, "read", read)
    plan = gain.rail.propose(actor, v, m)
    local = gain.local(actor, plan)
    with pytest.raises(ValueError, match="unmasked"):
        gain.local(actor, replace(plan, root=replace(v, board=(-2, *v.board[1:]))))
    with pytest.raises(ValueError):
        gain.fit([], [], False)
    for extra in (False, True):
        for target in (0, -1, 1):
            calls.clear()
            f = local + ([0.5, 1, -0.125, 0.125] if extra else [])
            player = gain.Once(gain.fit([f], [target], extra))
            assert player.propose(actor, v, plan.move) is None and not player.used
            c = player.propose(actor, v, m)
            assert (c is not None) == (target > 0)
            assert player.used and player.propose(actor, v, m) is None
            assert calls == ([7] if extra else [])
            if c and extra:
                assert gain.evidence(c.readings) == f[-4:]


def test_validation_results_never_change_the_prediction():
    cases = [study.Case(str(i), 0.0, float(i % 2), [i], [1]) for i in range(8)]
    models = study.fit(cases)
    first = study.summary(cases, models, 4)
    altered = study.summary(
        [replace(c, base=1.0, save=1 - c.save) for c in cases], models, 4
    )
    for name in models:
        assert first[name]["predictions"] == altered[name]["predictions"]
        assert first[name]["diff"] != altered[name]["diff"]


@pytest.mark.parametrize(
    "index,risks,initial",
    [
        (0, ((10, 1, 1),), ()),
        (1, ((9, 3, 3),), (9,)),
        (2, ((5, 1, 3), (8, 3, 3)), ()),
    ],
)
def test_missed_routes_from_both_seats(monkeypatch, index, risks, initial):
    from junqi.challenge119 import reverse
    from scripts import intent_misses as probe
    from scripts import rail_check

    row = json.loads(Path(__file__).with_name("intent_misses.json").read_text())[index]
    own, first, h = [0] * 30 + row["own"], row["first"], row["history"]
    assert (row["game"], len(h) + 1) == probe.CASES[index]
    v = reconstruct(own, 0, first, h)
    other = reconstruct(own[::-1], 1, first ^ 1, list(map(reverse, h)))
    assert v == other
    old = tuple(row["old"])
    monkeypatch.setattr(gain.rail, "pick", lambda actor, v, pool: min(pool))
    alarm = gain.rail.signals(gain.rail.Defence(v), old)
    assert tuple(s.source for s in alarm) == initial
    c = probe.consider(None, v, old)
    assert c == probe.consider(None, other, old)
    assert c.risks == risks
    assert c.accept("wide") and c.move != old
    assert rail_check.ck.guard(v, c.move)
    assert probe.consider(None, v, c.move) is None
