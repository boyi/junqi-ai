"""Retrospective certificate for control 79. Never called by a player."""

from functools import lru_cache

from junqi.search.evidence import Evidence, combat
from junqi.search.rescue import Defence
from scripts import route_check as rc
from scripts import trap196

# Public reply after the original decision, withheld from the player fixture.
REPLY = (46, 52, 3)


def inference(v, old):
    d = Defence(v)
    root = rc.State(list(v.board), d.guard.known, v.quiet)
    ((_, away),) = rc.advance(root, old)
    i, j, result = REPLY
    ranks = dict(rc.replies(away))[i, j]
    return Evidence(v.history).at[i], frozenset(
        r for r in ranks if combat(r, away.board[j]) == result
    )


def position(back):
    v, _, _, _, old = trap196.case(79)
    token, ranks = inference(v, old)
    d = Defence(v)
    if back:
        d, old = d.past(back)
    cell = Evidence(d.v.history).location[token]
    narrowed = d.guard.known[cell] & ranks
    if not narrowed:
        raise ValueError("inconsistent exchange")
    return d, old, cell, narrowed


def certificate(d, cell, ranks, limit=3):
    """One legal reply for every remaining identity, covering every continuation."""
    known = {**d.guard.known, cell: ranks}
    root = rc.State(list(d.v.board), known, d.v.quiet)

    def loss(s, move, depth):
        if 12 in s.known.get(move[1], ()):
            return False
        return all(
            away.quiet < 70
            and win(
                tuple(away.board), tuple(sorted(away.known.items())), away.quiet, depth
            )
            for _, away in rc.advance(s, move)
        )

    @lru_cache(maxsize=32768)
    def win(b, constraints, quiet, depth):
        away = rc.State(list(b), dict(constraints), quiet)
        attacks = [(m, rs) for m, rs in rc.replies(away) if rs == away.known[m[0]]]
        if any(b[m[1]] == 12 for m, _ in attacks):
            return True

        def doomed(s):
            replies = rc.moves(s.board, 0)
            return not replies or (
                depth > 1
                and s.quiet < 70
                and all(loss(s, a, depth - 1) for a in replies)
            )

        for m, rs in sorted(attacks, key=lambda x: (b[x[0][1]] <= 0, x[0][1] < 50)):
            if all(doomed(home) for _, home in rc.advance(away, m, rs)):
                return True
        return False

    return {
        a: next((n for n in range(1, limit + 1) if loss(root, a, n)), None)
        for a in d.v.actions
    }


if __name__ == "__main__":
    for back in range(4):
        d, old, cell, ranks = position(back)
        print(
            len(d.v.history) + 1,
            old,
            cell,
            sorted(ranks),
            certificate(d, cell, ranks, 4 if back == 3 else 3),
        )
