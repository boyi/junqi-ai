"""The decision may depend on an observed turn but never on a concealed swap."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from junqi import challenge191
from junqi.envs.game import bucket, private_setup, rotate
from junqi.search import engineer_watch, gate_trade
from junqi.search.advance140 import Promise, State
from junqi.search.rescue import Defence
from scripts import contrast198, drill198, fresh198
from scripts.branch_audit import unchanged


def test_schedules_keep_whole_armies_in_one_split_and_reverse_initiative():
    rows = list(fresh198.openings())
    assert len(rows) == 72
    for first, second in zip(rows[::2], rows[1::2], strict=True):
        assert first[:3] == second[:3] and (first[3], second[3]) == (0, 1)
    halves = {h for _, _, b, _ in rows for h in fresh198.fresh192.check.layout(b)}
    assert len(halves) == 72
    for split in ("train", "test"):
        for i, b, right in drill198.cases(split):
            assert right == bool(i % 2)
            assert not halves & fresh198.fresh192.check.layout(b)
            halves.update(fresh198.fresh192.check.layout(b))
            assert all(
                bucket(a) == (9 if split == "test" else i % 8)
                for a in (b[30:], fresh198.games.flip(b)[30:])
            )
    assert len(halves) == 72 + 4 * drill198.N


@pytest.mark.parametrize("i", [0, 1])
def test_only_the_turn_identifies_the_engineer(i):
    _, b, right = list(drill198.cases("train"))[i]
    (h0, v0), (h, v) = drill198.twins(b, right)
    old = (49, 44) if right else (45, 40)
    enemy = 29 if right else 25
    assert h0[:5] == h[:5] and h0[-1][2:] == h[-1][2:]
    assert not gate_trade.confirmed(v0, old)
    assert gate_trade.confirmed(v, old)
    assert Defence(v0).guard.known[enemy] == set(range(1, 8))
    assert Defence(v).guard.known[enemy] == {1}
    other = contrast198.bluff(b, right)
    assert other != b and other[30:] == b[30:]
    assert drill198.prefix(other, right, False) == h0
    with pytest.raises(ValueError):
        drill198.prefix(other, right, True)


@pytest.mark.parametrize("i,move,take", [(0, (38, 32), False), (33, (33, 34), True)])
def test_only_the_mover_may_supply_the_immediate_threat(i, move, take):
    _, b, right = list(drill198.cases("train"))[i]
    h, v = drill198.twins(b, right)[1]
    old = (49, 44) if right else (45, 40)
    offer = next(o for o in gate_trade.alternatives(v, old) if o.move == move)
    assert engineer_watch.threatens(None, v, old, offer) == take
    with pytest.raises(ValueError, match="quiet"):
        engineer_watch.threatens(None, v, old, replace(offer, move=old))
    bad = list(v.board)
    bad[offer.fixed[0]] = -1
    with pytest.raises(ValueError, match="unmasked"):
        engineer_watch.threatens(None, replace(v, board=tuple(bad)), old, offer)
    state = State(early=True, warned=True)
    base = SimpleNamespace(actor=None, step=lambda *args: (old, state))
    p = engineer_watch.Player(base)
    p.selector = lambda *args: offer
    args = private_setup(b, 0), 0, 0, h
    expected = (
        (move, replace(state, promise=Promise(v, move))) if take else (old, state)
    )
    assert p.step(*args, state) == expected
    assert p.trial[-1] is take
    assert p.step(*args, state) == (old, state)
    p = engineer_watch.Player(base)
    p.selector = lambda *args: offer
    assert p.step(*args, State(promise=Promise(v, old))) == (old, state)
    assert p.trial is None


@pytest.mark.parametrize("i,take", [(0, False), (33, True)])
def test_play_full_policy_and_compare_officer_in_disguise(i, take):
    root = Path(__file__).resolve().parents[1]
    if not all((root / name).is_file() for name in challenge191.FILES):
        pytest.skip("requires frozen weights")
    torch.set_num_threads(1)
    _, b, right = list(drill198.cases("train"))[i]
    (h0, v0), (h, v) = drill198.twins(b, right)
    base = fresh198.player()
    before = base.step(private_setup(b, 0), 0, 0, h0)
    for args in unchanged(v0, contrast198.bluff(b, right), 0, h0):
        p = engineer_watch.Player(base)
        m, s = p.step(*args)
        assert (rotate(m, args[1]), s) == before and p.trial is None
    p = engineer_watch.Player(base)
    m, post = p.step(private_setup(b, 0), 0, 0, h)
    root, old, offer, _, original, accepted = p.trial
    assert root == v and accepted is take
    assert (m, post) == (
        (offer.move, replace(original, promise=Promise(v, offer.move)))
        if take
        else (old, original)
    )
