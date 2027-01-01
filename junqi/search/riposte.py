"""Possible responses to a successful attack, computed before observing combat."""

from math import prod

from junqi._engine import moves
from junqi.envs.game import BASES, CAMPS
from junqi.models.engagement import posterior
from junqi.search.evidence import ORIGINS, Evidence, turns
from junqi.search.guard import Guard, after
from junqi.search.paired_reply import check


def valid(board, m):
    i, j = m
    return 7 <= board[i] <= 9 and board[j] == -13 and j not in BASES


def belief(search, v, ev, known):
    raw = posterior(search, v, ev, search.distribution(ev, v.history)).tolist()
    table = dict(zip(ORIGINS, raw, strict=True))
    result = {}
    for i, ranks in known.items():
        row = table[ev.at[i]]
        mass = sum(row[r - 1] for r in ranks)
        result[i] = {r: row[r - 1] / mass if mass else 1 / len(ranks) for r in ranks}
    return result


def challenges(g, m):
    """If the attack wins, enumerate legal immediate threats to any senior officer."""
    b = after(g.possible, *m)
    occupied = {i for i, r in enumerate(b) if r}
    for x, y in moves(b, 1):
        if not 7 <= b[y] <= 9 or turns(x, y, occupied):
            continue
        support = g.known[x]
        active = {r for r in support if b[y] <= r <= 10}
        if active:
            yield x, y, active


def alternatives(v, m):
    i, j = m
    small = []
    camps = []
    for x, y in v.actions:
        if y == j and 2 <= v.board[x] < v.board[i]:
            small.append((x, y))
        if (
            x == i
            and y in CAMPS
            and not v.board[y]
            and (y, j) in moves(after(list(v.board), x, y), 0)
        ):
            camps.append((x, y))
    return sorted(small), sorted(camps)


def pressure(v, g, ev, m, rows):
    """The union of marginal threats is a feature, not a joint probability."""
    check(v)
    i, j = m
    if not valid(v.board, m) or m not in v.actions:
        raise ValueError("expected a legal officer attack")
    p = v.history[-1][2] if v.history and v.history[-1][3] in (0, 1) else None
    rank = v.board[i]
    target = rows[j]
    data = {
        "rank": rank,
        "ply": min(120, len(v.history)),
        "depth": j // 5,
        "enemy": int(j < 30),
        "rail": int(j % 5 in (0, 4)),
        "camp": int(i in CAMPS),
        "moved": int(v.moved[j]),
        "target_last": int(p == j),
        "win": sum(z for r, z in target.items() if r < rank),
        "low": sum(z for r, z in target.items() if r <= 4),
        "hazard": target.get(10, 0),
        "mine": target.get(11, 0),
    }
    options = list(challenges(g, m))
    for name in ("same", "away"):
        threats = {}
        for x, y, ranks in options:
            if (name == "same") == (y == j):
                threats.setdefault(x, set()).update(ranks)
        probs = {x: sum(rows[x][r] for r in ranks) for x, ranks in threats.items()}
        bombs = {x: rows[x].get(10, 0) for x in threats}
        data.update(
            {
                name + "_n": len(threats),
                name + "_any": 1 - prod(1 - z for z in probs.values()),
                name + "_max": max(probs.values(), default=0.0),
                name + "_bomb": max(bombs.values(), default=0.0),
                name + "_certain": int(
                    any(g.known[x] == r for x, r in threats.items())
                ),
                name + "_camp": sum(x in CAMPS for x in threats),
                name + "_steps": max(
                    (min(4, ev.steps[ev.at[x]]) for x in threats), default=0
                ),
                name + "_moved": sum(v.moved[x] for x in threats),
                name + "_last": int(p in threats),
                name + "_last_prob": probs.get(p, 0.0),
                name + "_last_bomb": bombs.get(p, 0.0),
            }
        )
    data["naive"] = data["low"] * data["same_any"]
    return data


def features(search, v, m):
    check(v)
    ev = Evidence(v.history, stable_sampling=True)
    g = Guard(v, ev)
    return pressure(v, g, ev, m, belief(search, v, ev, g.known)), g
