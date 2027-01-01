"""Retain the quicker static route to a known flag when the critic wants to retreat."""

from junqi._engine import moves
from junqi.envs.game import BASES
from junqi.search.evidence import Evidence, combat
from junqi.search.guard import after, entrances
from junqi.search.paired_reply import check
from junqi.search.sampling import supported


def distance(board, known, flag, quiet, runner=None, *, speculative=False, limit=3):
    """One runner, other pieces stationary. At most one last defender to beat.

    Count at most limit moves. Return limit + 1 for longer or blocked routes.
    Do not infer survival against a real reply from this optimistic distance.
    """
    best = limit + 1
    for start, rank in enumerate(board):
        if (
            not 1 <= rank <= 10
            or start in BASES
            or (runner is not None and runner != start)
        ):
            continue
        seen = {start}
        queue = [(start, 0)]
        for src, n in queue:
            if n + 1 >= best or quiet + 2 * n + 1 >= 70:
                continue
            b = after(list(board), start, src) if src != start else board
            for i, j in moves(b, 0):
                if i != src:
                    continue
                if j == flag:
                    best = min(best, n + 1)
                elif not b[j] and j not in BASES and j not in seen:
                    seen.add(j)
                    queue.append((j, n + 1))
                elif (
                    speculative
                    and n + 2 < best
                    and j in entrances(flag)
                    and b[j] < 0
                    and j not in BASES
                    and any(combat(rank, x) == 1 for x in known[j])
                    and (j, flag) in moves(after(list(b), i, j), 0)
                ):
                    best = n + 2
    return best


def routes(v, q, *, speculative=False):
    check(v)
    if any(m not in v.actions or v.board[m[1]] for m in (q.old, q.move)):
        raise ValueError("expected two quiet moves")
    known = supported(Evidence(v.history))
    flags = [i for i in (1, 3) if known.get(i) == {12}]
    if len(flags) != 1:
        return 4, 4
    # The old move must launch the runner. Compare with either friendly runner
    # after the alternative. The speculative ablation allows either on both arms.
    return tuple(
        distance(
            after(list(v.board), *m),
            known,
            flags[0],
            v.quiet + 1,
            m[1] if m == q.old and not speculative else None,
            speculative=speculative,
        )
        for m in (q.old, q.move)
    )


class Preserve:
    def __init__(self, gate):
        self.gate = gate

    def __call__(self, actor, v, q):
        old, new = routes(v, q)
        return old >= new and self.gate(actor, v, q)


def capture(reply, dst):
    return bool(reply and reply[0] == 1 and reply[2] == dst and reply[3] in (1, 3))


class Contact:
    """Prefer the short critic, but play out likely immediate losses before deciding."""

    def __init__(self, nets, models, seed=15001):
        self.nets = nets
        self.models = models
        self.seed = seed

    def __call__(self, actor, v, q):
        from junqi.search import quiet_value as search

        old, new = routes(v, q)
        if old < new:
            return False
        tree = search.explore(actor, self.nets, v, q, self.seed, depth=2)
        _, paths = tree
        hits = sum(
            len(events) > 1 and capture(events[1], q.old[1])
            for (_, arm), (events, _) in paths.items()
            if not arm
        )
        if hits * 2 < search.paired.COUNT:
            gain = search.gain(search.probabilities(self.models, tree)["two"])
        else:
            # Pair both moves in exactly the same sampled worlds as the screen.
            boards = search.paired.sample(actor, self.nets, v, seed=self.seed)
            step = search.paired.policy(actor)
            pairs = []
            for i, b in enumerate(boards):
                row = []
                for arm in (0, 1):
                    result, line = search.paired.play(
                        step, v, q, b, search.DEPTH, bool(arm)
                    )
                    if line[:3] != paths[i, arm][0]:
                        raise ValueError("incompatible continuation")
                    row.append(result)
                pairs.append(row)
            gain = search.paired.stats(pairs)[0]
        return gain > search.value.MARGIN
