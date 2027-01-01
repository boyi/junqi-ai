"""Check each actual divergence using independent public replies and hidden variants."""

import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict

from junqi.envs.game import private_setup, reconstruct
from junqi.search.evidence import combat
from scripts import partition_check as ck
from scripts import rail_check
from scripts import rival_eval as trial
from scripts.branch_audit import unchanged, verify

ev = trial.ev
guard = trial.guard


def lost(b, v, move, h, t):
    if t + 1 == len(h):
        return False
    a = h[t + 1]
    j = a[2]
    rank = v.board[move[0]] if j == move[1] else 0 if j == move[0] else v.board[j]
    if not 7 <= rank <= 9 or a[3] not in (1, 3):
        return False
    origin = ck.Evidence(v.history).at[a[1]]
    attacker = -b[origin]
    if combat(attacker, rank) != a[3]:
        raise ValueError("wrong casualty")
    return a[3] == 1 or attacker == 10


def verify_mass(v, m, protected=None):
    _, s = next(ck.advance(ck.position(v), m))
    replies = dict(ck.replies(s))
    _, a, p = guard.distribution(ev.web.player.actor, trial.model, v, m)
    if (
        len(a) != len(replies)
        or set(a) != set(replies)
        or abs(float(p.sum()) - 1.0) > 1e-5
    ):
        raise ValueError("missing or repeated reply")
    risk = Counter()
    for n, (i, j) in enumerate(a):
        support = replies[i, j]
        for r, w in enumerate(p[n].tolist(), 1):
            if r not in support and w:
                raise ValueError("impossible attacker")
            if (
                r in support
                and 7 <= s.board[j] <= 9
                and (r == 10 or combat(r, s.board[j]) == 1)
            ):
                if j == protected:
                    raise ValueError("officer is still exposed")
                risk[j] += w
    return risk


def variants(v, first, h, old, q):
    s = ck.position(v)
    _, b = next(ck.advance(s, old))
    choices = [
        (i, rs)
        for (i, j), rs in ck.replies(b)
        if j == q.target and any(r > b.board[j] for r in rs)
    ]
    k, rs = max(choices, key=lambda pair: len(pair[1]))
    stats = Counter()
    for rank in sorted({min(rs), max(rs)}):
        sample = rail_check.sample(v, k, rank)
        for args in unchanged(v, sample, first, h):
            if (
                guard.propose(ev.web.player.actor, trial.model, reconstruct(*args), old)
                != q
            ):
                raise ValueError("private assignment changed screen")
            stats["inputs"] += 1
    if not verify.covers(s, q.move, q.depth) or (
        q.depth < 3 and verify.covers(s, old, q.depth + 1)
    ):
        raise ValueError("unverified defence")
    return stats


def check(item):
    (part, r), row = item
    b, f, h, y = r["board"], r["first"], r["events"], r["score"]
    if (part, r["group"], r["game"], y) != (
        row["split"],
        row["group"],
        row["game"],
        row["base"],
    ) or ev.arena.result(b, f, h) != y:
        raise ValueError("changed control")
    own = private_setup(b, 0)
    hit = trial.find(ev.web.player.actor, trial.model, own, f, h)
    if not hit:
        if set(row) != {"split", "group", "game", "base"}:
            raise ValueError("spurious change")
        return Counter(games=1)
    if row.get("pending"):
        if trial.execute(b, f) != (h, y) or set(row) != {
            "split",
            "group",
            "game",
            "base",
            "pending",
        }:
            raise ValueError("missing planned move")
        return Counter(games=1, pending=1)
    t, q = hit
    old = tuple(h[t][1:3])
    v = reconstruct(own, 0, f, h[:t])
    line = h[:t] + row["suffix"]
    if (
        row["at"] != t
        or json.loads(json.dumps(asdict(q))) != row["screen"]
        or (old[0] == q.move[0]) != row["same_piece"]
        or tuple(line[t][1:3]) != q.move
        or ev.arena.result(b, f, line) != row["score"]
    ):
        raise ValueError("inconsistent change")
    a = verify_mass(v, old)
    z = verify_mass(v, q.move, q.move[1])
    if abs(a[q.target] - q.before) > 1e-5 or abs(sum(z.values()) - q.residual) > 1e-5:
        raise ValueError("inconsistent probabilities")
    stats = variants(v, f, h[:t], old, q)
    before = lost(b, v, old, h, t)
    after = lost(b, v, q.move, line, t)
    stats.update(games=1, plays=1, losses_before=int(before), losses_after=int(after))
    label = "true" if before else "false"
    stats[label + "_net"] += row["score"] - y
    stats[label + "_same"] += int(row["same_piece"])
    return stats


def run(folder, source, output, parts, workers):
    count = Counter()
    with (
        output.open() as f,
        ProcessPoolExecutor(
            workers, initializer=trial.setup, initargs=(folder,)
        ) as pool,
    ):
        rows = zip(trial.data.records(source, parts), map(json.loads, f), strict=True)
        for c in pool.map(check, rows):
            count.update(c)
    print(dict(count))


if __name__ == "__main__":
    run(**trial.arguments())
