"""An abandoned attack should not leave its attacker open to immediate capture."""

from junqi._engine import moves
from junqi.search.evidence import Evidence, combat
from junqi.search.guard import Guard, after
from junqi.search.secure_draw import guaranteed


def exposed(guard, quiet, attacker):
    # Other opposing ranks affect occupancy but not the legality of this
    # piece's move. Check movement and combat for the *same* possible rank.
    board = after(guard.possible, *quiet)
    square = quiet[1] if quiet[0] == attacker else attacker
    for i, ranks in guard.known.items():
        previous = board[i]
        for rank in sorted(ranks):
            if rank > 10 or combat(rank, board[square]) != 1:
                continue
            board[i] = -rank
            if (i, square) in moves(board, 1):
                return True
        board[i] = previous
    return False


def reconsider(v, original, proposal):
    if original is proposal:
        return proposal
    attack = v.actions[original.index(max(original))]
    quiet = v.actions[proposal.index(max(proposal))]
    if not v.board[attack[1]] or v.board[quiet[1]]:
        return proposal
    guard = Guard(v, Evidence(v.history))
    if not guaranteed(v, guard, quiet) and exposed(guard, quiet, attack[0]):
        return original
    return proposal
