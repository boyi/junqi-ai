"""Check the three-ply certificate by replaying legal moves in full invented armies."""

from random import Random

from junqi._engine import Game, coverage_status

from junqi.envs.game import rotate
from junqi.search.evidence import Evidence, combat
from junqi.search.rescue import Defence
from junqi.search.sampling import Sampler, opening, supported
from scripts import partition_check as ck
from scripts.branch_audit import unchanged
from scripts.reexposure_games import flip


def exercise(v, old, source, rank):
    i, j = old
    evidence = Evidence((*v.history, (0, i, j, 1, v.board[i], -1, -1)))
    sampler = Sampler(evidence, [[1] * 12] * 25)
    layout = sampler.draw(Random(211), fixed={evidence.at[source]: rank})
    board = opening(v)
    for token, piece in layout.items():
        board[token] = -piece
    first = v.history[0][0] if v.history else 0
    events = [[*e[:4], *e[5:]] for e in v.history]
    results = []
    for _, side, f, h in unchanged(v, board, first, events):
        army = flip(board) if side else board

        def after(army=army, f=f, h=h, side=side):
            g = Game(army, f)
            for event in h:
                if g.step(tuple(event[1:3])) != event:
                    raise ValueError("different replay")
            if g.step(rotate(old, side))[3] != 1 or g.is_terminal():
                raise ValueError("first hit unavailable")
            if g.step(rotate((source, j), side))[3] not in (1, 3):
                raise ValueError("missed reply")
            return g

        game = after()
        options = (
            []
            if game.is_terminal()
            else [m for m in game.get_legal_actions() if rotate(m, side)[1] == j]
        )
        # Trading leaves the square empty. Simply moving onto it scores zero.
        results.append(any(after().step(m)[3] in (1, 3) for m in options))
    if len(results) != 2 or results[0] != results[1]:
        raise ValueError("different response after rotation")
    return results[0]


def certificate(v, old, rs):
    i, j = old
    pos = ck.position(v)
    won = next(q for key, q in ck.advance(pos, old) if key[2] == 1)
    won.known = supported(Evidence((*v.history, (0, i, j, 1, v.board[i], -1, -1))))
    certain = {
        x
        for (x, y), ranks in ck.replies(won)
        if y == j
        and ranks == won.known[x]
        and all(combat(r, v.board[i]) in (1, 3) for r in ranks)
    }
    if sorted(certain) != [r.source for r in rs]:
        raise ValueError("wrong set of threats")
    for r in rs:
        if r.ranks != tuple(sorted(won.known[r.source])):
            raise ValueError("wrong conditional support")
        for rank in r.ranks:
            if exercise(v, old, r.source, rank) != (rank in r.recoverable):
                raise ValueError("wrong third-ply exchange")
    return sum(len(r.ranks) for r in rs)


def safe(v, old, q):
    d = Defence(v)
    retries = 0
    for move in q.options:
        i, j = move
        pos = ck.position(v)
        ((_, next_pos),) = ck.advance(pos, move)
        targets = {j} if old[0] == i else {j, old[0]}
        for (x, y), ranks in ck.replies(next_pos):
            if y in targets and any(
                combat(r, next_pos.board[y]) in (1, 3) for r in ranks
            ):
                raise ValueError("exposed alternative")
        # The live proof uses canonical flag-right orientation. Recheck in the
        # recorded orientation, where the order of explored nodes can differ.
        result = coverage_status(v.board, d.masks, v.quiet, move, 3, 24000)
        if result is None:
            retries += 1
            result = coverage_status(v.board, d.masks, v.quiet, move, 3, 500000)
        if result is not True:
            raise ValueError("unverified flag defence")
    return retries
