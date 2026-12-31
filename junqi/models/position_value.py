"""Terminal value after a move, restricted to the acting player's information."""

from junqi._engine import moves
from junqi.envs.game import BASES, CAMPS
from junqi.models.after_value import encode as summary
from junqi.search.evidence import Evidence, turns
from junqi.search.guard import after, entrances
from junqi.search.paired_reply import check
from junqi.search.sampling import supported

BASIC = 61
WIDTH = BASIC + 8 * 6 + 3 * 6 + 6


def features(board, history, quiet):
    """Aggregate contacts by victim rank and by the attacker's public record."""
    if (
        not history
        or history[-1][3] not in (0, 1, 2, 3)
        or bool(history[-1][3]) == bool(quiet)
    ):
        raise ValueError("inconsistent last action and quiet count")
    base = summary(board, history, quiet)
    ev = Evidence(history)
    known = supported(ev)
    flag = board.index(12)
    home = entrances(flag)
    occupied = {i for i, r in enumerate(board) if r}
    active = {a: sorted(r for r in ranks if r <= 10) for a, ranks in known.items()}
    b = list(board)
    for a, ranks in active.items():
        b[a] = -ranks[0] if ranks else -13
    own = moves(b, 0)
    ready = {i for i, j in own}
    attack = {i for i, j in own if b[j] < 0}
    exposed, loose, traded = set(), set(), set()
    sources = {}
    for a, j in moves(b, 1):
        if b[j] <= 0:
            continue
        ranks = [1] if turns(a, j, occupied) else active[a]
        if 10 in ranks or b[j] in ranks or b[j] == 10:
            traded.add(j)
        peak = max((r for r in ranks if r <= 9), default=0)
        if peak <= b[j]:
            continue
        exposed.add(j)
        # The opponent's departure may unblock a counter along the railway.
        reply = after(b, a, j)
        if not any(y == j and reply[x] >= peak for x, y in moves(reply, 0)):
            loose.add(j)
            sources.setdefault(a, set()).add(j)
    x = []
    for cells in (ready, attack, exposed, loose, traded, CAMPS, home, range(30)):
        x.extend(sum(board[i] == r for i in cells) for r in (1, 6, 7, 8, 9, 10))
    for lo, hi in ((0, 0), (1, 1), (2, 25)):
        cells = [i for i in active if lo <= ev.kills[ev.at[i]] <= hi and i not in BASES]
        victims = set().union(*(sources.get(i, ()) for i in cells))
        x.extend(
            [
                len(cells),
                sum(i >= 30 for i in cells),
                sum(i in CAMPS for i in cells),
                sum(i in home for i in cells),
                len(victims),
                max((board[j] for j in victims), default=0),
            ]
        )
    dst = history[-1][2]
    previous = history[-2][2] if len(history) > 1 else -1
    x.extend(
        [
            dst in exposed,
            dst in loose,
            dst in traded,
            dst in attack,
            previous in sources,
            dst in sources.get(previous, ()),
        ]
    )
    return base + x


def encode(v, move):
    check(v)
    i, j = move
    if move not in v.actions or v.board[j] or v.quiet >= 69:
        raise ValueError("expected a legal quiet move")
    history = v.history + ((0, i, j, 0, v.board[i], -1, -1),)
    return features(after(list(v.board), i, j), history, v.quiet + 1)
