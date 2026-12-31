import json
from pathlib import Path

import pytest

from junqi.envs.game import reconstruct, rotate
from junqi.search.home_attack import ProtectFlagPlayer, safer_attack
from junqi.search.rescue import Defence
from scripts.recall_trial import verify


def test_hidden_intruder_opens_flag_lane():

    g = json.loads(Path(__file__).with_name("home_view.json").read_text())
    events = g["events"]
    own = [0] * 30 + g["own"]
    v = reconstruct(own, 0, events[0][0], events)
    a, b = (55, 50), (46, 50)
    assert safer_attack(v, b) == b
    verify(v, a, b, policy=safer_attack)
    d = Defence(v)
    assert not d.check([a, b], 2, False) and not d.check([a, b], 2, True)
    full = d.masks[50]
    for r in sorted(d.guard.known[50]):
        d.masks[50] = 1 << r
        lost = d.check([a, b], 2, False)
        assert (a in lost) == (3 <= r <= 8)
        assert (b in lost) == (r == 8)
    d.masks[50] = full & ~(1 << 8)
    assert d.check([a, b], 2, True) == {b}

    class Stub:
        def step(self, *args):
            return rotate(a, 1), True

    rotated = [
        [
            1 - p,
            *rotate((i, j), 1),
            k,
            59 - y if y >= 0 else -1,
            59 - x if x >= 0 else -1,
        ]
        for p, i, j, k, x, y in events
    ]
    assert ProtectFlagPlayer(Stub()).step(own[::-1], 1, rotated[0][0], rotated) == (
        rotate(b, 1),
        True,
    )


def test_never_turn_an_inconclusive_defence_into_a_certificate(monkeypatch):

    g = json.loads(Path(__file__).with_name("home_view.json").read_text())
    ev = g["events"]
    v = reconstruct([0] * 30 + g["own"], 0, ev[0][0], ev)
    check = Defence.check

    def single(self, moves, depth, hold):
        if hold and self.masks[50].bit_count() > 1:
            return set()
        return check(self, moves, depth, hold)

    monkeypatch.setattr(Defence, "check", single)
    assert safer_attack(v, (55, 50)) == (55, 50)
    with pytest.raises(ValueError):
        safer_attack(v, (55, 55))


def test_veto_preserves_baseline_and_declines_unrelated_moves(monkeypatch):
    from junqi.agents import inference
    from junqi.search.home_attack import ProtectTrialPlayer

    g = json.loads(Path(__file__).with_name("home_view.json").read_text())
    ev = g["events"]
    args = ([0] * 30 + g["own"], 0, ev[0][0], ev)
    a, b = (55, 50), (46, 50)

    class Stub:
        actor = None

        def step(self, *xs):
            return a, True

    p = ProtectTrialPlayer(Stub())
    for best, expected in ((a, a), (b, b)):
        monkeypatch.setattr(
            inference,
            "probabilities",
            lambda _, v, m=best: [int(k == m) for k in v.actions],
        )
        assert p.step(*args) == (expected, True)
        assert p.step(*args, True) == (a, True)
