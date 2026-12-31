"""Check both certificates with ordinary movement, combat and the game referee."""

from collections import Counter
from random import Random

from junqi._engine import Game, moves

from junqi.challenge119 import reverse
from junqi.envs.game import rotate
from junqi.search.evidence import Evidence
from junqi.search.paired_reply import check
from junqi.search.sampling import Sampler, opening, supported
from junqi.search.tree import Simulation
from scripts.route_check import State, advance, replies


def position(v):
    check(v)
    known = supported(Evidence(v.history))
    if set(known) != {i for i, x in enumerate(v.board) if x < 0}:
        raise ValueError("unknown location")
    return State(list(v.board), known, v.quiet)


def safe(s, m):
    """Survive the next enemy turn, including defeat by immobilisation."""
    for _, q in advance(s, m):
        if q.quiet >= 70:
            continue
        for a, rs in replies(q):
            if q.board[a[1]] == 12 or any(
                not moves(r.board, 0) for _, r in advance(q, a, rs)
            ):
                return False
    return True


def guard(v, m):
    """Construct one shared reply per observable (move, outcome) pair."""
    s = position(v)
    if m not in v.actions:
        raise ValueError("illegal defence")
    plan = {}
    for x, q in advance(s, m):
        if q.quiet >= 70:
            continue
        for a, rs in replies(q):
            for y, r in advance(q, a, rs):
                options = moves(r.board, 0)
                if options and r.quiet >= 70:
                    continue
                response = next((b for b in options if safe(r, b)), None)
                if response is None or (x, y) in plan:
                    raise ValueError("uncovered or repeated attack")
                plan[x, y] = response
    return plan


def refute(s, m, remaining=2):
    """Enemy strategy for all compatible states given one of its own ranks."""
    if 12 in s.known.get(m[1], ()):
        return None
    plan = {}
    for x, q in advance(s, m):
        if q.quiet >= 70:
            return None
        board = q.board.copy()
        for i, rs in q.known.items():
            board[i] = -max(rs)
        # Include only attacks legal even for the least mobile identity.
        attacks = moves(board, 1)
        attacks.sort(key=lambda a: (q.board[a[1]] != 12, a[1] < 50, q.board[a[1]] == 0))
        for a in attacks:
            if q.board[a[1]] == 12:
                plan[x] = (a, {})
                break
            children = continuations(q, a, remaining)
            if children is not None:
                plan[x] = (a, children)
                break
        else:
            return None
    return plan


def continuations(q, a, remaining):
    branches = {}
    for y, r in advance(q, a, q.known[a[0]]):
        options = moves(r.board, 0)
        if options and (remaining == 1 or r.quiet >= 70):
            return None
        branches[y] = {}
        for b in options:
            tree = refute(r, b, remaining - 1)
            if not tree:
                return None
            branches[y][b] = tree
    return branches


def draw(v, d, rank, seed):
    if rank not in d.support:
        raise ValueError("unsupported rank")
    ev = Evidence(v.history, stable_sampling=True)
    b = opening(v)
    sampler = Sampler(ev, [[1] * 12] * 25)
    for token, r in sampler.draw(Random(seed), fixed={ev.at[d.cell]: rank}).items():
        b[token] = -r
    if Simulation(b, v.history).decision() != v:
        raise ValueError("changed view")
    return b


def exercise(board, v, m, tree, seat):
    """After committing to a refutation, replay every response in a real game."""
    prefix = [tuple(e[:4] + e[5:]) for e in v.history]
    initial = [-x for x in board[::-1]] if seat else board

    def play(game, m):
        e = game.step(rotate(m, seat))
        return reverse(e) if seat else tuple(e)

    def visit(pair, move, path):
        game = Game(initial, prefix[0][0] ^ seat if prefix else seat)
        for e in prefix + path:
            if play(game, e[1:3]) != e:
                raise ValueError("illegal branch")
        x = play(game, move)
        attack, answers = pair[x[1:4]]
        y = play(game, attack)
        if game.is_terminal():
            if game.get_rewards()[seat] != -1:
                raise ValueError("refutation failed")
            return [tuple(path + [x, y])]
        replies = answers[y[1:4]]
        return [
            p
            for a in game.get_legal_actions()
            for p in visit(replies[rotate(a, seat)], rotate(a, seat), path + [x, y])
        ]

    return sorted(visit(tree, m, []))


def verify(c):
    v = c.root
    s = position(v)
    result = Counter(covered=len(guard(v, c.move)))
    for d in c.risks:
        if tuple(sorted(s.known[d.cell])) != d.support:
            raise ValueError("different support")
        for r in d.ranks:
            root = State(s.board, {**s.known, d.cell: frozenset({r})}, s.quiet)
            tree = refute(root, c.old)
            if not tree:
                raise ValueError("no conditional refutation")
            board = draw(v, d, r, 13200 + r)
            lines = exercise(board, v, c.old, tree, 0)
            if not lines or lines != exercise(board, v, c.old, tree, 1):
                raise ValueError("different result on rotation")
            result["conditions"] += 1
            result["leaves"] += len(lines)
            result["flag"] += sum(p[-1][3] == 4 for p in lines)
    return result
