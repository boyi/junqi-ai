"""An unobserved mine and a second blocker may salvage a lost flag race."""

import json
from dataclasses import replace
from pathlib import Path
from random import Random

import pytest

from junqi.envs.game import reconstruct, rotate
from junqi.search import mine_probe
from junqi.search.evidence import ORIGINS, Evidence
from junqi.search.rescue import Defence
from junqi.search.sampling import Sampler, opening
from junqi.search.tree import Simulation


def case():
    row = json.loads(Path(__file__).with_name("mine_probe.json").read_text())
    return reconstruct(row["own"], 0, row["events"][0][0], row["events"])


def sample(v, h):
    e = Evidence(v.history)
    fixed = {e.at[k]: r for k, r in ((h, 12), (6, 11), (7, 11))}
    b = opening(v)
    for t, r in (
        Sampler(e, [[1.0] * 12 for _ in ORIGINS]).draw(Random(456), fixed=fixed).items()
    ):
        b[t] = -r
    return b


OLD = (34, 38)
PROBE = (34, 6)


def test_only_one_unresolved_move():
    v = case()
    assert len(v.actions) == 28
    assert set(v.actions) - Defence(v).check(v.actions, 2, False) == {PROBE}
    assert mine_probe.attempt(v, PROBE) is None
    assert mine_probe.attempt(v, OLD) == mine_probe.Probe(
        PROBE, ((1, 12), (6, 11), (7, 11))
    )


def test_every_legal_response_and_other_headquarters():
    v = case()
    plan = mine_probe.attempt(v, OLD)
    for h in (1, 3):
        b = sample(v, h)
        start = Simulation(b, v.history)
        u = start.decision()
        assert v == u and mine_probe.attempt(u, OLD) == plan
        start.move(PROBE)
        replies = start.decision().actions
        assert replies
        for reply in replies:
            s = Simulation(b, v.history)
            s.move(PROBE)
            s.move(reply)
            if h == 1:
                assert not s.game.is_terminal()
                capture = plan.reply(s.decision())
                assert capture == (6, 1)
                s.move(capture)
                assert s.game.get_rewards()[0] == 1
        # An unchanged quiet observation must prompt the same attempt
        # when the actual headquarters is elsewhere.
        s = Simulation(b, v.history)
        s.move(PROBE)
        s.move(rotate((48, 53), 1))
        assert plan.reply(s.decision()) == (6, 1)
        s.move((6, 1))
        assert (s.game.is_terminal() and s.game.get_rewards()[0] == 1) == (h == 1)


def test_refuse_unmasked_missing_witness_and_unrelated_response(monkeypatch):
    v = case()
    b = list(v.board)
    b[6] = -11
    with pytest.raises(ValueError, match="unmasked"):
        mine_probe.attempt(replace(v, board=tuple(b)), OLD)
    with pytest.raises(ValueError, match="illegal"):
        mine_probe.attempt(v, (0, 1))
    assert mine_probe.attempt(v, OLD).reply(v) is None
    monkeypatch.setattr(mine_probe, "feasible", lambda *_: False)
    assert mine_probe.attempt(v, OLD) is None
