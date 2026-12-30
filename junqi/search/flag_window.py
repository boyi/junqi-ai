"""Certify a next-turn flag opportunity, separately under every possible flag location."""

from copy import copy

from junqi._engine import moves
from junqi.search.evidence import Evidence, combat
from junqi.search.guard import after, entrances
from junqi.search.paired_reply import check
from junqi.search.sampling import supported


def conditioned(evidence, flag):
    """Condition the matching, including the ranks already spent on dead pieces."""
    e = copy(evidence)
    e.options = evidence.options.copy()
    e.options[e.at[flag]] = frozenset({12})
    return supported(e)


def survives(board, attacker, known):
    """Check every compatible mobile rank of each single reply source.

    Other enemy identities do not change that source's move geometry. A reply
    can only win first by taking our flag, or prevent the adjacent capture by
    removing the attacker. The attacker otherwise has a legal move, so no
    blockade is possible. The caller rules out a quiet draw.
    """
    for cell, ranks in known.items():
        for rank in ranks:
            if rank > 10:
                continue
            alt = board.copy()
            alt[cell] = -rank
            for src, dst in moves(alt, 1):
                if src != cell:
                    continue
                if board[dst] == 12 or (
                    dst == attacker and combat(rank, board[attacker]) != 2
                ):
                    return False
    return True


def windows(v, actions):
    """For each quiet move, return the HQs where it secures an adjacent attack.

    A singleton is conditional. It does not disclose which HQ holds the flag.
    The same next move works against every surviving reply under that condition.
    """
    check(v)
    result = {m: set() for m in actions}
    for m in result:
        if m not in v.actions or v.board[m[1]]:
            raise ValueError("expected a legal quiet move")
    if v.quiet >= 68:
        return result
    e = Evidence(v.history)
    known = supported(e)
    if set(known) != {i for i, r in enumerate(v.board) if r < 0}:
        raise ValueError("inconsistent public history")
    for flag in (1, 3):
        if 12 not in known.get(flag, ()):
            continue
        adjacent = entrances(flag)
        replies = None
        for move, secured in result.items():
            dst = move[1]
            if dst not in adjacent:
                continue
            b = after(list(v.board), *move)
            if (dst, flag) not in moves(b, 0):
                continue
            if replies is None:
                replies = conditioned(e, flag)
            if survives(b, dst, replies):
                secured.add(flag)
    return result
