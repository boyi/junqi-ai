"""Synthetic games only. The regression fixture contains public moves, no enemy ranks."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
from junqi._engine import Game

from junqi.envs.game import private_setup, reconstruct
from junqi.models.flag_signal import draws
from junqi.search import mine_guard, relay_guard
from scripts import conditional192 as trial
from scripts import fresh192, last192, once192
from scripts.branch_audit import unchanged

CASES = json.loads(Path(__file__).with_name("public192.json").read_text())


def case(i):
    _, _, b, f = list(fresh192.openings())[i - 1]
    h = CASES[str(i)]["events"]
    g = Game(b, f)
    for e in h:
        assert g.step(tuple(e[1:3])) == e
    v = reconstruct(private_setup(b, 0), 0, f, h)
    return b, f, h, v, tuple(CASES[str(i)]["move"])


def test_fixed_blocks_no_extra_votes_for_rotations():
    jobs = list(fresh192.openings())
    assert len(jobs) == 96
    for i in range(0, 96, 4):
        block = jobs[i : i + 4]
        assert [(n, s, f) for n, s, _, f in block] == [
            (i // 4, s, f) for s in ("screen", "reserve") for f in (0, 1)
        ]
        assert len({tuple(b[:30]) for _, _, b, _ in block}) == 1
        assert len({tuple(b[30:]) for _, _, b, _ in block}) == 2


@pytest.mark.parametrize("i,x", [(9, 45), (18, 26), (22, 5)])
def test_possible_engineer_never_becomes_a_revealed_piece(i, x):
    b, f, h, v, old = case(i)
    assert not relay_guard.alarm(v, old)
    for army in (b, *draws(v, 2, 19202)):
        for args in unchanged(v, army, f, h):
            obs = reconstruct(*args)
            d = trial.possible(obs, old)
            assert next(trial.attackers(d, old)) == x
            assert d.masks[x].bit_count() > 1 and d.masks[x] & (1 << 1)
            assert obs.board[x] == -13
            assert mine_guard.holds(d, old, 2)
    unmasked = list(v.board)
    unmasked[x] = -1
    with pytest.raises(ValueError, match="unmasked"):
        trial.possible(replace(v, board=tuple(unmasked)), old)


def test_budget_exhaustion_and_earlier_cover(monkeypatch):
    _, _, _, v, old = case(22)
    monkeypatch.setattr(trial, "extended_defence", lambda *args: False)
    assert trial.possible(v, old) is None
    _, _, _, v, old = case(4)
    assert last192.defend(v, old, 3) == (
        False,
        True,
        [(38, 34), (38, 39), (38, 44)],
        [],
    )
    b, f, h, v, old = case(33)
    before = reconstruct(private_setup(b, 0), 0, f, h[:-2])
    assert last192.defend(before, tuple(h[-2][1:3]), 3)[0]
    assert last192.defend(v, old, 2) == (False, False, [(59, 54)], [])
    _, _, _, v, old = case(76)
    assert last192.defend(v, old, 2) == (False, True, [(47, 52), (53, 52)], [])


def test_deeper_loss_proofs_distinguish_delay_from_an_escape():
    _, _, _, v, _ = case(4)
    assert len(v.actions) == 13 and last192.unresolved(v, 4) == []
    b, f, h, v, _ = case(76)
    assert len(v.actions) == 24 and last192.unresolved(v, 3) == []
    earlier = reconstruct(private_setup(b, 0), 0, f, h[:35])
    assert len(earlier.actions) == 32
    assert last192.unresolved(earlier, 4) == [(50, 5)]


def test_bad_scores_are_not_paired(tmp_path):
    b, f, h, _, _ = case(4)
    job = next(iter(fresh192.openings()))
    source = tmp_path / "games"
    source.write_text(
        json.dumps({"block": job[0], "layout": job[1], "board": b, "first": f}) + "\n"
    )
    with pytest.raises(ValueError, match="unexpected opening"):
        list(fresh192.read(source))
    r = {"events": h, "score": 0}
    stale = {"game": 4, "before": 0, "score": 1, "entries": []}
    with pytest.raises(ValueError, match="unexplained"):
        once192.validate(4, r, stale)


def test_once_keeps_the_continuation_but_cannot_interrupt_it_again(monkeypatch):
    b, f, h, v, old = case(9)
    own = private_setup(b, 0)

    class Base:
        actor = None

        def step(self, own, side, first, events, pending):
            return old, trial.State()

    monkeypatch.setattr(
        trial.relay_trial, "Record", lambda _: type("Record", (), {"player": Base()})
    )
    monkeypatch.setattr(relay_guard, "choose", lambda *args: (46, 40))
    single = once192.Once()
    first, post = single.step(own, 0, f, h)
    assert first == (46, 40) and post.depth == 2 and post.root == v
    assert single.step(own, 0, f, h) == (old, trial.State())
    assert once192.Once().step(own, 0, f, h) == (first, post)


def test_empty_tail_does_not_count_as_a_change():
    _, _, h, _, _ = case(4)
    r = {"events": h, "score": 0}
    stale = {
        "game": 4,
        "before": 0,
        "score": 1,
        "screen": 0,
        "entries": [0],
        "tail": [],
    }
    with pytest.raises(ValueError, match="bad intervention"):
        once192.validate(4, r, stale)
