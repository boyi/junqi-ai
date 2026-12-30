"""Falsify the five-turn certificate with an independent full-width referee tree."""

import json
from collections import Counter
from pathlib import Path

from junqi._engine import Game

from junqi.envs.game import reconstruct
from junqi.search.tree import Simulation
from scripts.window_audit import worlds


def advance(game, cell, turn, leaves):
    assert turn <= 5 and game.current_player() == 0
    board = game.get_global_state()[0]
    assert game.get_legal_actions()
    for action in game.get_legal_actions():
        branch = Game.position(board, 0)
        branch.step(action)
        assert not branch.is_terminal()
        # Same opposing strategy in every branch. It only needs the legal
        # rail destinations. Try L2 after reaching K2.
        replies = branch.get_legal_actions()
        targets = [56] if cell == 51 else range(51, cell)
        step = next((cell, j) for j in targets if (cell, j) in replies)
        branch.step(step)
        if branch.is_terminal():
            assert branch.result()[0] == 1
            leaves[turn] += 1
        else:
            advance(branch, step[1], turn + 1, leaves)


def test_every_defending_line_and_every_reply_to_the_counterattack():
    x = json.loads(Path(__file__).with_name("after_sacrifice.json").read_text())
    v = reconstruct([0] * 30 + x["own"], 0, 0, x["events"][:120])
    # Game.position resets the quiet clock. Even an entirely quiet path
    # cannot reach 70 inside this ten-ply check.
    assert v.quiet + 10 < 70
    boards = list(worlds(v, 940012))
    assert len(boards) == 2
    for _, b in boards:
        s = Simulation(b, v.history)
        assert s.decision() == v
        # The referee alone sees these synthetic ranks.
        board = s.game.get_global_state()[0]
        game = Game.position(board, 0)
        game.step((11, 17))
        game.step((9, 54))
        leaves = Counter()
        advance(game, 54, 2, leaves)
        assert leaves == {3: 1455, 4: 3408, 5: 782}
        game = Game.position(board, 0)
        for m in [(36, 30), (9, 54), (11, 6)]:
            game.step(m)
        assert game.get_legal_actions()
        for reply in game.get_legal_actions():
            branch = Game.position(game.get_global_state()[0], 1)
            branch.step(reply)
            assert not branch.is_terminal()
            branch.step((6, 1))
            assert branch.result() == (0, "flag")
