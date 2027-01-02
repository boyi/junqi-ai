"""Compare a quiet alternative on sampled armies, then check on the original setup."""

from functools import lru_cache

from junqi._engine import Game

from junqi.agents.inference import neural_prior
from junqi.challenge119 import reverse
from junqi.envs.game import Memory, private_setup, reconstruct, rotate
from junqi.search import paired_reserve
from junqi.search.paired_reply import check
from junqi.search.pursuit import screen


def quiet(net, v, m):
    check(v)
    if m not in v.actions or v.board[m[0]] != 10 or v.board[m[1]] != -13:
        raise ValueError("expected a bomb attack")
    scores = neural_prior(net, v)
    options = [
        a
        for a, p in zip(v.actions, scores, strict=True)
        if p > 0 and a[0] != m[0] and not v.board[a[1]] and v.board[a[0]] != 10
    ]
    if not options:
        return None
    safe = screen(v, m, options, require_three=True)
    return max(
        (a for a in v.actions if a in safe),
        key=dict(zip(v.actions, scores, strict=True)).get,
        default=None,
    )


def play(choose, v, b, f, h, m, side):
    army = [-x for x in reversed(b)] if side else b
    env = Game(army, f ^ side)
    mem = [Memory(private_setup(army, s), s, f ^ side) for s in (0, 1)]

    def advance(event):
        for obs in mem:
            obs.push(event)
        return list(reverse(event) if side else event)

    for e in h:
        if advance(env.step(rotate(e[1:3], side))) != list(e):
            raise ValueError("different history")
    if env.current_player() != side or mem[side].decision() != v:
        raise ValueError("different view")
    line = [advance(env.step(rotate(m, side)))]
    while not env.is_terminal():
        s = env.current_player()
        move = choose(mem[s].decision())
        line.append(advance(env.step(rotate(move, s))))
    return (env.get_rewards()[side] + 1) / 2, line


def evaluate(player, v, f, h, m):
    a = quiet(player.actor, v, m)
    if a is None:
        return []

    @lru_cache(maxsize=512)
    def choose(u):
        p = neural_prior(player.actor, u)
        return u.actions[p.index(max(p))]

    pairs = []
    for b in paired_reserve.sample(
        player.actor, player.base.nets, v, count=12, seed=17835
    ):
        row = []
        for choice in (m, a):
            args = (choose, v, b, f, h, choice)
            score, line = play(*args, 0)
            if (score, line) != play(*args, 1):
                raise ValueError("asymmetric rollout")
            retry = bool(len(line) > 2 and line[2][:3] == [0, *m])
            row.append((score, retry))
        pairs.append(row)
    return pairs


def compare(job):
    from scripts import reexposure_games as games
    from scripts.early_resolve import Start

    tag, b, f, h, m = job
    base = games.ev.web.player
    own = private_setup(b, 0)
    v = reconstruct(own, 0, f, h)
    a = quiet(base.actor, v, m)
    if not a:
        return {"key": tag, "skip": True}
    pairs = evaluate(base, v, f, h, m)
    result = []
    for choice in (m, a):

        def players(move=choice):
            return tuple(Start(base, h, move) for _ in range(2))

        line, y, *_ = games.verified(b, f, players)
        if line[: len(h)] != h or line[len(h)][:3] != [0, *choice]:
            raise ValueError("different fork")
        result.append((y, len(line) > len(h) + 2 and line[len(h) + 2][:3] == [0, *m]))
    return {
        "key": tag,
        "actions": [m, a],
        "points": [sum(r[0] for r in arm) for arm in zip(*pairs, strict=True)],
        "retry": sum(pair[1][1] for pair in pairs),
        "full": result,
    }


def jobs(paths):
    from scripts import reexposure_games as games

    cases = (
        ("172", 7, 0, 20),
        ("173", 74, 0, 25),
        ("175", 87, 1, 29),
        ("177", 261, 1, 5),
    )
    for tag, path in zip(cases, paths, strict=True):
        name, n, s, k = tag
        g = list(games.stream(path))[n - 1]
        if (g["group"], g["game"]) != (name, n):
            raise ValueError("different study")
        b, f, h = games.orient(g["board"], g["first"], g["events"], s)
        if h[k][0]:
            raise ValueError("wrong side")
        yield tag, b, f, h[:k], tuple(h[k][1:3])


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    from scripts import reexposure_games as games

    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("paths", type=Path, nargs=4)
    a = p.parse_args()
    games.write(a.output, 1, compare, jobs(a.paths))
