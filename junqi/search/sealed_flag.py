"""Keep a certified draw when an intact mine ring rules out taking the flag."""

from junqi.envs.game import BASES
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard, entrances
from junqi.search.secure_draw import guaranteed


def sealed(board, known):
    """Sufficient condition only. Blockade can still win the game.

    A flag has three road entrances and no rail connection. Only an
    engineer or bomb can clear a mine. Pieces in a base cannot leave.
    """
    if any(r in (1, 10) and i not in BASES for i, r in enumerate(board)):
        return False
    flags = [i for i, ranks in known.items() if 12 in ranks]
    return bool(flags) and all(
        known.get(j) == {11} for i in flags for j in entrances(i)
    )


def preserve(v, original, proposal):
    if v.quiet not in (68, 69) or original is proposal:
        return proposal
    quiet = v.actions[original.index(max(original))]
    attack = v.actions[proposal.index(max(proposal))]
    if v.board[quiet[1]] or not v.board[attack[1]]:
        return proposal
    guard = Guard(v, Evidence(v.history))
    if sealed(v.board, guard.known) and guaranteed(v, guard, quiet):
        return original
    return proposal
