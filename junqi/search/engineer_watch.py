"""Let the delayed exchange create an immediate threat to the identified engineer."""

from junqi._engine import moves
from junqi.models import gate_return
from junqi.search import gate_trade
from junqi.search.guard import after
from junqi.search.paired_reply import check


def threatens(_actor, v, _old, offer):
    """Before an opponent reply, can the moved piece take or trade a known engineer?"""
    check(v)
    src, dst = offer.move
    if offer.move not in v.actions or v.board[dst]:
        raise ValueError("expected a legal quiet offer")
    b = after(list(v.board), src, dst)
    return any(i == dst and j in offer.fixed for i, j in moves(b, 0))


class Player(gate_trade.Player):
    """A rejected proposal consumes the one opportunity, exactly as in 197."""

    def __init__(self, base):
        super().__init__(base, accept=threatens, selector=gate_return.identified)
