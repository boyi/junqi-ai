"""Replay every live rank assignment and defence of the 132 regression."""

import json
from collections import Counter
from pathlib import Path

from junqi._engine import Game

from junqi.envs.game import reconstruct, rotate
from junqi.search import secured_attack
from scripts import breakthrough_audit, route_check
from scripts.branch_audit import unchanged


def fixture():
    case = json.loads(Path("tests/secured_attack.json").read_text())
    h = case["history"]
    return reconstruct([0] * 30 + case["own"], 0, h[0][0], h), tuple(case["old"])


def enumerate_defences(v, old):
    proof = secured_attack.start(v, old)
    if not proof or v.quiet + 2 * proof.depth - 1 >= 70:
        raise ValueError("need a proof entirely before the quiet deadline")
    check = route_check.verify(proof)
    h = [list(e[:4] + e[5:]) for e in v.history]
    leaves = Counter()
    openings = set()
    roots = set()
    paths = set()

    def visit(board, path):
        # Position resets the clock and revealed flags. Neither affects
        # legal play here. The proof key uses only moves and combat results.
        side = len(path) % 2
        reverse = [-r for r in board[::-1]]
        game = Game.position(board, side)
        if game.is_terminal() or len(path) >= 2 * proof.depth - 1:
            raise ValueError("unexpected end of proof")
        if side:
            moves = game.get_legal_actions()
            mirrored = Game.position(reverse, 1 - side).get_legal_actions()
            if set(moves) != {rotate(m, 1) for m in mirrored}:
                raise ValueError("different legal defences")
            if len(path) == 1:
                roots.update(moves)
        else:
            moves = [proof.choices[path]]
            paths.add(path)
        for m in moves:
            g = Game.position(board, side)
            z = Game.position(reverse, 1 - side)
            event = g.step(m)
            flipped = z.step(rotate(m, 1))
            if (
                flipped[:4] != [1 - side, *rotate(m, 1), event[3]]
                or g.is_terminal() != z.is_terminal()
            ):
                raise ValueError("seat changed outcome")
            if g.is_terminal():
                if (
                    g.get_rewards()[0] != 1
                    or z.get_rewards()[1] != 1
                    or g.result()[1] != z.result()[1]
                ):
                    raise ValueError("refuted strategy")
                leaves[len(path) + 1, g.result()[1]] += 1
            else:
                next_board = g.get_global_state()[0]
                if z.get_global_state()[0] != [-x for x in next_board[::-1]]:
                    raise ValueError("seat changed position")
                visit(next_board, path + (tuple(event[1:4]),))

    for army, board in breakthrough_audit.formations(v):
        if board in openings:
            raise ValueError("duplicate live assignment")
        openings.add(board)
        for args in unchanged(v, army, h[0][0], h):
            if secured_attack.start(reconstruct(*args), old) != proof:
                raise ValueError("inconsistent masked proof")
        visit(board, ())
    if not leaves:
        raise ValueError("empty audit")
    return dict(check), len(openings), len(roots), len(paths), dict(leaves)


if __name__ == "__main__":
    print(enumerate_defences(*fixture()))
