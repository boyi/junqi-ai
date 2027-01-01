"""Check the restricted proof against independent, exact small positions."""

import json
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import pytest
from junqi._engine import column_race, moves

from junqi.challenge119 import reverse
from junqi.envs.game import reconstruct, rotate
from junqi.search import column
from junqi.search.evidence import combat


def step(board, quiet, move):
    a, b = move
    x, y = board[a], board[b]
    end = combat(abs(x), abs(y)) if y else 0
    state = list(board)
    state[a] = 0
    state[b] = 0 if end == 3 else y if end == 2 else x
    return tuple(state), 0 if y else quiet + 1


@lru_cache(None)
def close_enough(src, flag, turns):
    if src == flag:
        return True
    if not turns:
        return False
    board = [0] * 60
    board[src] = -3
    return any(close_enough(j, flag, turns - 1) for _, j in moves(board, 1))


@lru_cache(maxsize=16384)
def forced(board, quiet, src, depth):
    # Only one enemy officer. Enumerate every legal reply, without using
    # Rust's distance table, masks, entrance shortcuts or fuel limits.
    if quiet >= 70 or board[src] >= 0 or -12 not in board:
        return False
    flag = board.index(12)
    for a, j in moves(board, 1):
        assert a == src
        if not close_enough(j, flag, depth - 1):
            continue
        if j == flag:
            return True
        b, q = step(board, quiet, (a, j))
        replies = moves(b, 0)
        if not replies:
            return True
        if q >= 70 or b[j] >= 0:
            continue
        if all(forced(*step(b, q, m), j, depth - 1) for m in replies):
            return True
    return False


def masked(b):
    board = [-13 if -12 < x < 0 else x for x in b]
    masks = [1 << -x if x < 0 else 0 for x in b]
    return board, masks


@pytest.mark.parametrize("flip", [False, True])
@pytest.mark.parametrize("quiet,depth", [(0, 1), (0, 2), (0, 3), (68, 3), (69, 3)])
@pytest.mark.parametrize("rank,defender", [(4, 6), (7, 3), (6, 6), (8, 10)])
def test_exact_legal_replies(quiet, depth, rank, defender, flip):
    b = [0] * 60
    b[1], b[56], b[42], b[46], b[52] = -12, 12, -rank, defender, 3
    if flip:
        b = [b[i - i % 5 + 4 - i % 5] for i in range(60)]
    src = b.index(-rank)
    options = moves(b, 0)
    loss = [forced(*step(b, quiet, m), src, depth) for m in options]
    for hold in (True, False):
        flags = column_race(*masked(b), quiet, options, src, depth, hold, 1_000_000)
        assert flags == [x != hold for x in loss]


def test_unknown_identity_or_timeout_does_not_prove_a_result():
    b = [0] * 60
    b[1], b[56], b[51], b[52] = -12, 12, -7, 5
    board, masks = masked(b)
    masks[51] |= 1 << 4
    for hold in (False, True):
        assert column_race(board, masks, 0, [(52, 51)], 51, 2, hold, 500) == [False]
        assert not any(column_race(board, masks, 0, moves(b, 0), 51, 3, hold, 0))
    for rank in (1, 10, 11):
        masks[51] = 1 << rank
        with pytest.raises(ValueError, match="ordinary"):
            column_race(board, masks, 0, [], 51, 3, True, 100)


def example(index):
    row = json.loads(Path(__file__).with_name("column_views.json").read_text())[index]
    args = [0] * 30 + row["own"], 0, row["first"], row["events"]
    return args, tuple(row["old"])


@pytest.mark.parametrize("idx,src,rank", [(0, 33, 8), (1, 42, 8)])
def test_only_the_last_interceptor_is_held_back(idx, src, rank, monkeypatch):
    args, old = example(idx)
    v = reconstruct(*args)
    q = column.inspect(v, old)
    assert q.threat == column.Threat(src, rank, bool(idx))
    assert q.depth == 5 and len(q.moves) == (5 if idx else 18)
    assert old not in q.moves
    assert all(m in v.actions and not v.board[m[1]] for m in q.moves)
    assert column.accepts(q.threat, old, "exposed") == (not idx)
    assert column.accepts(q.threat, old, "cross")
    monkeypatch.setattr(column, "pick", lambda actor, v, moves: moves[0])
    base = SimpleNamespace(
        actor=None, step=lambda own, seat, *_: (rotate(old, seat), column.State())
    )
    agent = column.Player(base)
    move, post = agent.step(*args)
    assert move == q.moves[0] and post.plan.remaining == 4 and post.used
    own, _, f, h = args
    other = agent.step(own[::-1], 1, f ^ 1, [reverse(e) for e in h])
    assert other == (rotate(move, 1), post)
    with pytest.raises(ValueError, match="stale"):
        post.plan.advance(v)
    assert agent.step(*args, column.Pending(used=True))[0] == old
    assert column.Player(base, follow=False).step(*args)[1].plan is None


@pytest.mark.parametrize(
    "index,move,next_step,other",
    [
        (0, (44, 34), (33, 38), (11, 5)),
        (1, (45, 46), (42, 48), (23, 17)),
    ],
)
def test_follow_only_the_same_public_piece(index, move, next_step, other):
    args, old = example(index)
    root = reconstruct(*args)
    choice = column.inspect(root, old)
    assert move in choice.moves
    p = column.Plan(root, move, choice.threat, 4)

    def after(reply):
        return reconstruct(
            *args[:3], args[3] + [[0, *move, 0, -1, -1], [1, *reply, 0, -1, -1]]
        )

    assert p.advance(after(next_step)).source == next_step[1]
    v = after(other)
    assert p.advance(v) is None
    assert column.continue_race(None, v, v.actions[0], p) == (v.actions[0], None)


def test_hidden_ranks_and_illegal_actions_are_rejected():
    from dataclasses import replace

    args, old = example(0)
    v = reconstruct(*args)
    full = list(v.board)
    full[33] = -8
    with pytest.raises(ValueError, match="unmasked"):
        column.inspect(replace(v, board=tuple(full)), old)
    with pytest.raises(ValueError, match="illegal"):
        column.target(v, (old[0], old[0]))
    assert not column.target(replace(v, quiet=60), old)
    b = [0] * 60
    b[1], b[56], b[51], b[52] = -12, 12, -7, 5
    with pytest.raises(ValueError, match="illegal"):
        column_race(*masked(b), 0, [(51, 56)], 51, 2, False, 120)
    with pytest.raises(ValueError, match="depth"):
        column_race(*masked(b), 0, [], 51, 0, False, 120)
