"""Test conditional flag pressure and distinguish a timeout from an unsafe move."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
from junqi._engine import Game, coverage_status

from junqi import challenge119
from junqi.challenge119 import reverse
from junqi.envs.game import private_setup, reconstruct, rotate
from junqi.search import checked_entry, entry_follow, officer_entry
from junqi.search.evidence import combat
from scripts import entry_audit, entry_ranks, officer_swap

ROOTS = Path(__file__).with_name("officer_roots.json")


def root(i):
    r = json.loads(ROOTS.read_text())[i]
    own = [0] * 30 + r["own"]
    h = r["events"]
    return own, h, reconstruct(own, 0, r["first"], h), tuple(r["old"])


def test_flag_approach_after_sacrificing_engineer():
    _, _, v, old = root(0)
    p = entry_follow.inspect(v, old)
    assert p.covered and not p.certain
    assert p.arrival == (0, 31, 8, 1, -1, -1)
    assert p.counters.keys() == {(1, 7, 8, k, -1, -1) for k in (1, 3)}
    for proof in p.counters.values():
        assert proof.depth == 2 and proof.choices[()] == (5, 8)
    counts = entry_audit.verify(p)
    assert counts["responses"] == 50
    assert counts["recaptures"] == counts["proved"] == 2
    missing = dict(p.counters)
    missing.popitem()
    with pytest.raises(ValueError, match="missing public response"):
        entry_audit.verify(replace(p, counters=missing))
    short = entry_follow.inspect(v, old, budgets=((2, 0),))
    assert not short.covered and not any(short.counters.values())
    assert not entry_follow.candidates(replace(v, quiet=68))
    board = list(v.board)
    board[8] = -11
    with pytest.raises(ValueError, match="unmasked"):
        entry_follow.inspect(replace(v, board=tuple(board)), old)


def test_arrival_without_recapture_and_uncovered_recaptures():
    _, _, v, old = root(1)
    p = entry_follow.inspect(v, old)
    assert p.covered and not p.certain and not p.counters
    _, _, v, old = root(2)
    p = entry_follow.inspect(v, old)
    assert not p.covered and len(p.counters) == 4
    assert entry_audit.verify(p)["proved"] == 0


def test_one_hidden_swap_keeps_observation_and_changes_result_both_seats():
    samples = list(entry_ranks.families())
    assert len(samples) == 2
    for _, h, v in samples:
        variants = dict(entry_ranks.variants(v))
        assert variants.keys() == set(range(2, 9))
        for rank, army in variants.items():
            assert sum(a != b for a, b in zip(army, variants[7], strict=True)) == (
                0 if rank == 7 else 2
            )
            for seat in (0, 1):
                b = [-x for x in army[::-1]] if seat else army
                first = h[0][0] ^ seat
                game = Game(b, first)
                history = [game.step(rotate(e[1:3], seat)) for e in h]
                assert reconstruct(private_setup(b, seat), seat, first, history) == v
                assert game.step(rotate((11, 6), seat))[3] == combat(v.board[11], rank)


@pytest.mark.parametrize(
    ("i", "expected"),
    [(1, [True, False, False]), (2, [True, True, False]), (3, [True, True, None])],
)
def test_unknown_coverage_is_distinct_from_failure(i, expected):
    _, _, v, old = root(i)
    masks = officer_entry.defence.Defence(v).masks
    assert [
        coverage_status(v.board, masks, v.quiet, old, k, 1_000_000) for k in range(1, 4)
    ] == expected


@pytest.mark.skipif(
    not all((ROOTS.parents[1] / name).is_file() for name in challenge119.FILES),
    reason="frozen 140 checkpoints",
)
def test_abstention_and_one_opportunity_per_game():
    entry_ranks.ev.web.setup()
    base = entry_ranks.ev.web.player
    for i, move in enumerate(((7, 11), (47, 46), (11, 15)), 1):
        own, h, v, old = root(i)
        q = officer_entry.propose(base, v, old)
        assert q.move == move and q.accepts("cover")
        assert q.accepts("pressure") == (i == 3)
        assert q.accepts("risk") == (i != 2)
        for seat in (0, 1):
            args = (
                own[::-1] if seat else own,
                seat,
                h[0][0] ^ seat,
                list(map(reverse, h)) if seat else h,
            )
            player = checked_entry.Checked(base)
            action, state = player.step(*args)
            assert rotate(action, seat) == (old if i == 3 else move)
            assert state.offer == q
            assert state.remaining == (0 if i == 3 else q.depth - 1)
            action, _ = player.step(*args, replace(state, remaining=0))
            assert rotate(action, seat) == old


def test_swap_stress_cases_change_exactly_two_pieces():
    cases = list(officer_swap.jobs())
    assert len(cases) == 24
    assert {x[0] for x in cases} == set(officer_swap.MOVES)
    for a, b in zip(cases[::2], cases[1::2], strict=True):
        assert a[:3] == b[:3] and (a[3], b[3]) == (2, 1)
        assert sorted(a[4]) == sorted(b[4])
        assert sum(i != j for i, j in zip(a[4], b[4], strict=True)) == 2


def test_refuse_attack_when_opponent_can_take_our_flag_first():
    own, h, _, attack = root(5)
    assert h[-1][:4] == [1, 26, 51, 1]
    for seat in (0, 1):
        v = reconstruct(
            own[::-1] if seat else own,
            seat,
            h[0][0] ^ seat,
            list(map(reverse, h)) if seat else h,
        )
        # The general at B1 could reach A1, but K2 can already take L2.
        assert entry_follow.inspect(v, attack) is None
        # Even if the proposer omitted that threat, the independent replay
        # must stop at the rival flag capture before considering our reply.
        invalid = entry_follow.Threat(v, attack, (0, 5, 0, 1, -1, -1), False, {})
        with pytest.raises(ValueError, match="enemy can take our flag"):
            entry_audit.verify(invalid)
