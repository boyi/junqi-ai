"""Recheck each intervention with independent move generation and alternative armies."""

import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict

from junqi._engine import Game, moves

from junqi.envs.game import CAMPS, private_setup, reconstruct, rotate
from junqi.search.evidence import combat
from scripts import partition_check as ck
from scripts import rail_check
from scripts import screen_eval as trial
from scripts.branch_audit import unchanged, verify

ev = trial.ev
screen = trial.screen


def routes(v, old, rank):
    """Use only the attacker's stipulated rank. Other enemy squares stay masked."""
    k = v.history[-1][2]
    s = ck.position(v)
    s.known[k] = frozenset({rank})
    flag = v.board.index(12)

    def captures(q, src):
        if any(
            j == src and combat(q.board[i], rank) in (1, 3)
            for i, j in moves(q.board, 0)
        ):
            return
        for a, ranks in ck.replies(q):
            if a[0] != src or rank not in ranks or q.board[a[1]] in (0, 12):
                continue
            for (_, j, out), state in ck.advance(q, a, {rank}):
                if out == 1:
                    yield j, state

    _, q = next(ck.advance(s, old))
    for j, r in captures(q, k):
        for t, u in captures(r, j):
            if any(
                z == t and combat(u.board[i], rank) in (1, 3)
                for i, z in moves(u.board, 0)
            ):
                continue
            if (t, flag) in dict(ck.replies(u)):
                yield j, t


def trade(b, first, h, q, x, seat):
    k = h[-1][2]
    _i, camp = q.move
    initial = [-r for r in b[::-1]] if seat else b
    game = Game(initial, first ^ seat)
    for event in h:
        game.step(rotate(event[1:3], seat))
    for move, expected in ((q.move, 0), ((k, x), 1), ((camp, x), 3)):
        if game.is_terminal() or game.step(rotate(move, seat))[3] != expected:
            raise ValueError("no exchange at advertised square")


def verify_screen(v, first, h, old, q):
    k = v.history[-1][2]
    i, camp = q.move
    s = ck.position(v)
    ranks = s.known[k]
    if (
        v.board[i] != 10
        or camp not in CAMPS
        or v.board[camp] != 0
        or not ranks <= set(range(6, 10))
        or not q.paths
    ):
        raise ValueError("not a confirmed officer threat")
    _, post = next(ck.advance(s, q.move))
    if (camp, k) not in moves(post.board, 0):
        raise ValueError("no immediate pressure from camp")
    if set(q.paths) != set(routes(v, old, min(ranks))):
        raise ValueError("inconsistent two-take path")
    if not verify.covers(s, q.move, q.depth) or (
        q.depth < 3 and verify.covers(s, old, q.depth + 1)
    ):
        raise ValueError("unsafe move")
    stats = Counter(paths=len(q.paths))
    for rank in sorted(ranks):
        if not set(q.paths) <= set(routes(v, old, rank)):
            raise ValueError("path fails at a higher rank")
        b = rail_check.sample(v, k, rank)
        for args in unchanged(v, b, first, h):
            if screen.propose(ev.web.player.actor, reconstruct(*args), old) != q:
                raise ValueError("screen changed on an unseen assignment")
            stats["inputs"] += 1
            for x in {j for j, _ in q.paths}:
                trade(b, first, h, q, x, args[1])
                stats["trades"] += 1
    return stats


def audit(item):
    job, row = item
    group, i, b, f, h, base = job
    if (
        (group, i) != (row["group"], row["game"])
        or ev.arena.result(b, f, h) != row["base"]
        or (base is not None and base != row["base"])
    ):
        raise ValueError("invalid control")
    own = private_setup(b, 0)
    hit = trial.find(ev.web.player.actor, own, f, h)
    stats = Counter(games=1)
    if not hit:
        if set(row) != {"game", "group", "base"}:
            raise ValueError("unexplained intervention")
        return stats
    t, q = hit
    old = tuple(h[t][1:3])
    same = old[0] == q.move[0]
    if same != row["same_piece"]:
        raise ValueError("changed source piece")
    if row.get("pending"):
        if base is None or "score" in row or "screen" in row:
            raise ValueError("spurious prior plan")
        alt, y = h, base
    else:
        alt, y = h[:t] + row["suffix"], row["score"]
        if (
            t != row["at"]
            or tuple(alt[t][1:3]) != q.move
            or ev.arena.result(b, f, alt) != y
            or json.loads(json.dumps(asdict(q))) != row["screen"]
        ):
            raise ValueError("invalid played line")
        v = reconstruct(own, 0, f, h[:t])
        stats.update(verify_screen(v, f, h[:t], old, q))
        stats.update(played=1, retained=int(same))
    if base is not None:
        player = screen.Player(ev.web.player, same_piece=True)
        expected = (alt, y) if same else (h, base)
        for seat in (0, 1):
            if ev.arena.play(player, b, f, seat) != expected:
                raise ValueError("same-piece replay mismatch")
            if row.get("pending") and ev.arena.play(
                screen.Player(ev.web.player), b, f, seat
            ) != (h, base):
                raise ValueError("prior plan did not veto")
            stats["replays"] += 1
    return stats


def run(source, output, fast, workers, count):
    stats = Counter()
    with (
        output.open() as file,
        ProcessPoolExecutor(workers, initializer=ev.web.setup) as pool,
    ):
        pairs = zip(trial.sample(source, fast), map(json.loads, file), strict=True)
        for summary in pool.map(audit, pairs, chunksize=16 if fast else 1):
            stats.update(summary)
    if stats["games"] != count or (fast and count != 2 * int(fast[1])):
        raise ValueError("incomplete audit")
    print(dict(stats))


if __name__ == "__main__":
    run(**trial.arguments())
