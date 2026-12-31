from collections import Counter
from dataclasses import replace

import pytest

from junqi.challenge114 import FILES, ROOT, load
from junqi.envs.game import reconstruct
from junqi.search.breakthrough import BreakthroughPlayer
from junqi.search.flag_probe import Pending, ProbePlayer, resume, routes, start
from junqi.search.sampling import opening
from scripts.flag_probe_audit import armies, audit, paths, position

OLD = (9, 4)
PROBE = (8, 3)


def raw(v):
    return [(a, b, c, d, x, y) for a, b, c, d, _, x, y in v.history]


def test_all_short_rushes_and_observable_replies():
    v = position()
    assert len(list(armies(v))) == 40
    assert len(set(paths(v))) == 8
    assert {(38, *tail) for tail in routes(v.board, 38)} == set(paths(v))
    root = start(v, OLD)
    assert root.move == PROBE
    replies = dict(root.branches)
    assert set(replies) == {(38, j) for j in (34, 39, 42, 43, 44)}
    assert replies[38, 44].move == (9, 44)
    assert replies[38, 42].move == (9, 54)
    assert dict(replies[38, 42].branches)[42, 48].move == (54, 52)


def test_horizontal_mirror():
    def flip(i):
        return i // 5 * 5 + 4 - i % 5 if i >= 0 else i

    v = position()
    h = [(p, flip(i), flip(j), o, flip(x), flip(y)) for p, i, j, o, x, y in raw(v)]
    own = opening(v)
    other = reconstruct([own[flip(i)] for i in range(60)], 0, h[0][0], h)
    plan = start(other, (5, 0))
    assert plan.move == (6, 1)
    assert dict(plan.branches)[36, 42].move == (5, 50)


def test_mask_deadline_and_illegal_proposal():
    v = position()
    b = list(v.board)
    b[38] = -8
    with pytest.raises(ValueError, match="unmasked"):
        start(replace(v, board=tuple(b)), OLD)
    with pytest.raises(ValueError, match="illegal"):
        start(v, (9, 3))
    assert start(v, PROBE) is None
    assert start(replace(v, quiet=60), OLD) is None


def test_public_deviation_and_stale_commitment():
    v = position()
    p = Pending(v, start(v, OLD))

    def after(a, b):
        return reconstruct(opening(v), 0, 1, [*raw(v), a, b])

    short = after((0, 8, 3, 2, -1, -1), (1, 38, 42, 0, -1, -1))
    assert resume(short, p).move == (9, 54)
    retreat = after((0, 8, 3, 2, -1, -1), (1, 38, 33, 0, -1, -1))
    assert resume(retreat, p) is None
    wrong = after((0, 9, 4, 0, -1, -1), (1, 38, 42, 0, -1, -1))
    with pytest.raises(ValueError, match="stale"):
        resume(wrong, p)
    with pytest.raises(ValueError, match="stale"):
        resume(v, p)


def test_prior_commitment_has_priority(monkeypatch):
    v = position()
    marker = object()
    monkeypatch.setattr(BreakthroughPlayer, "step", lambda *args: (OLD, marker))
    player = object.__new__(ProbePlayer)
    assert player.step(opening(v), 0, 1, raw(v)) == (OLD, marker)
    monkeypatch.setattr(BreakthroughPlayer, "step", lambda *args: (OLD, None))
    assert player.step(opening(v), 0, 1, raw(v), marker) == (OLD, None)
    assert player.step(opening(v), 0, 1, raw(v))[0] == PROBE


@pytest.mark.skipif(
    not (ROOT / FILES[0]).is_file(), reason="optional local 061 weights"
)
def test_real_players_on_every_route_and_both_sides():
    v = position()
    _, base = load()
    player = ProbePlayer(*(ROOT / name for name in FILES))
    assert audit(v, base.player.step) == Counter(win=160, blocked=20, loss=140)
    assert audit(v, player.step) == Counter(win=160, blocked=20, intercept=140)


def test_all_contact_outcomes_without_checkpoint(monkeypatch):
    def old(self, own, side, first, events, pending=None):
        from junqi.envs.game import rotate

        assert len(events) == 49 and pending is None
        return rotate(OLD, side), None

    monkeypatch.setattr(BreakthroughPlayer, "step", old)
    player = object.__new__(ProbePlayer)
    assert audit(position(), player.step) == Counter(win=160, blocked=20, intercept=140)


def test_trial_refuses_misaligned_layout():
    from scripts.flag_probe_trial import screen

    with pytest.raises(ValueError, match="unpaired"):
        list(
            screen(((3, {"key": ["sample"]}),), {"n": 2, "key": ["sample"]}, Counter())
        )
