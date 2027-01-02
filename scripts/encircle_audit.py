"""Replay every live assignment and legal reply from private regression fixtures."""

import json
from collections import Counter
from pathlib import Path

from junqi._engine import Game, route_plan

from junqi.challenge119 import reverse
from junqi.envs.game import reconstruct, rotate
from junqi.search import encircle, route_attack
from junqi.search.sampling import opening
from scripts import breakthrough_audit, route_check, route_variants
from scripts.branch_audit import unchanged

CASES = Path("tests/encircle_view.json")


def fixtures(path=CASES):
    for r in json.loads(path.read_text()):
        if set(r) != {"own", "events", "old", "tag"} or len(r["own"]) != 30:
            raise ValueError(
                "expected only own layout, public events and original proposal"
            )
        h = r["events"]
        yield r["tag"], reconstruct([0] * 30 + r["own"], 0, h[0][0], h), tuple(r["old"])


def verify(v, old, proof):
    """The arbiter sees the initial army. Decisions use the same public tree."""
    if not proof or proof.root != v:
        raise ValueError("missing proof")
    h = route_variants.public(v)
    first = h[0][0]
    own = opening(v)
    branches = Counter()
    first_replies = set()
    used = set()
    armies = set()

    def visit(board, tail):
        # Always replay the prefix. Game.position would reset the quiet clock.
        game = Game(board, first)
        mirrored = Game([-x for x in board[::-1]], first ^ 1)
        for e in h + tail:
            if game.step(tuple(e[1:3])) != e or tuple(
                mirrored.step(rotate(e[1:3], 1))
            ) != reverse(e):
                raise ValueError("replay changed")
        if len(tail) >= 2 * proof.depth or mirrored.is_terminal() != game.is_terminal():
            raise ValueError("late or asymmetric line")
        if game.is_terminal():
            if game.get_rewards()[0] != 1 or mirrored.result() != (1, game.result()[1]):
                raise ValueError("not a win on both sides")
            branches[len(tail), game.result()[1]] += 1
            return
        legal = game.get_legal_actions()
        if set(mirrored.get_legal_actions()) != {rotate(m, 1) for m in legal}:
            raise ValueError("changed legal actions")
        if game.current_player() == 0:
            state = reconstruct(own, 0, first, h + tail)
            move = proof.move(state)
            used.add(tuple(tuple(e[1:4]) for e in tail))
            # Independently reconstruct the rotated private observation.
            rev = [reverse(e) for e in h + tail]
            if reconstruct(own[::-1], 1, first ^ 1, rev) != state or move not in legal:
                raise ValueError("nonpublic move")
            visit(board, tail + [game.step(move)])
        else:
            if len(tail) == 1:
                first_replies.update(legal)
            for reply in legal:
                child = Game(board, first)
                for e in h + tail:
                    child.step(tuple(e[1:3]))
                visit(board, tail + [child.step(reply)])

    for b, live in breakthrough_audit.formations(v):
        if live in armies:
            raise ValueError("duplicate assignment")
        armies.add(live)
        for args in unchanged(v, b, first, h):
            if encircle.start(reconstruct(*args), old) != proof:
                raise ValueError("hidden ranks or seat changed plan")
        visit(b, [])
    if not armies or not branches:
        raise ValueError("empty audit")
    return len(armies), len(first_replies), len(used), dict(sorted(branches.items()))


def audit():
    for tag, v, old in fixtures():
        usage = []
        proof = encircle.start(v, old, usage=usage)
        if not proof:
            raise ValueError("lost regression")
        depth, budget = next(
            pair for pair in encircle.BUDGETS if pair[0] == proof.depth
        )
        prior, spent = route_plan(
            v.board, route_attack.masks(v), v.quiet, depth, old, budget, True
        )
        print(
            tag, "move", proof.choices[()], "usage", usage, "narrow", bool(prior), spent
        )
        print("masks", route_check.verify(proof))
        print("assignments, replies, paths, wins", verify(v, old, proof), flush=True)


if __name__ == "__main__":
    audit()
