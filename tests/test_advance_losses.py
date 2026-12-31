"""Last move of batch 139 game 33, with two compatible identities on B4."""

import json
from pathlib import Path

from junqi._engine import Game

from junqi.envs.game import private_setup, reconstruct, rotate
from scripts import rail_check
from scripts.advance_losses import inspect, retreats

ROOT = Path(__file__).parents[1]


def test_exit_depends_on_public_risk_not_the_identity_on_b4():
    record = json.loads((ROOT / "tests/advance_33.json").read_text())
    own = [0] * 30 + record["own"]
    first, h = record["first"], record["events"]
    kind, move, exposure, safe = inspect(own, first, h)
    assert kind == "safe_alternative" and move == (11, 6)
    assert exposure.can_lose and not exposure.always_exposed and not exposure.can_win
    assert set(safe) == {(11, 10), (11, 15), (11, 16), (11, 17)}
    v = reconstruct(own, 0, first, h[:-2])
    for rank in (7, 11):
        b = rail_check.sample(v, 8, rank)
        for seat in (0, 1):
            initial = [-x for x in reversed(b)] if seat else b
            g = Game(initial, first ^ seat)
            events = [g.step(rotate(e[1:3], seat)) for e in h[:-2]]
            assert (
                reconstruct(private_setup(initial, seat), seat, first ^ seat, events)
                == v
            )
            g.step(rotate(move, seat))
            reply = rotate((8, 6), seat)
            assert (reply in g.get_legal_actions()) == (rank == 7)
            if rank == 7:
                g.step(reply)
                assert g.result() == (1 - seat, "blocked")


def test_walk_back_to_the_earlier_loss_of_options():
    r = json.loads((ROOT / "tests/advance_33.json").read_text())
    assert retreats([0] * 30 + r["own"], r["first"], r["events"]) == [
        (57, 1, 8, 0, 4, 0, 0),
        (55, 1, 14, 1, 9, 5, 0),
        (53, 3, 23, 1, 1, 0, 0),
        (51, 3, 23, 2, 23, 23, 4),
        (49, 3, 20, 3, 20, 16, 2),
    ]
