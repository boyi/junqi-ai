"""Post-hoc test of a diversion veto, with a full replay for every affected game."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from junqi.envs.game import private_setup
from junqi.models.flag_signal import draws
from junqi.search import gift210 as gift
from junqi.search.evidence import Evidence
from scripts import archive204, duel210, effect208, effect210, field210
from scripts.branch_audit import unchanged
from scripts.fresh198 import games, player


def previous(base, b, first, h):
    own = private_setup(b, 0)
    pending = None
    for k, e in enumerate(h):
        if not e[0]:
            m, pending = base.step(own, 0, first, h[:k], pending)
            if tuple(m) != tuple(e[1:3]):
                raise ValueError("changed prefix plan")
    return pending


def check(job, data, nets):
    _, b, first, h, y = job
    if "tail" not in data or data["tail"][0][3]:
        return None
    k = data["ply"] - 1
    v, old = next((v, m) for t, v, m in archive204.decisions(b, first, h) if t == k)
    move = tuple(data["tail"][0][1:3])
    base = duel210.Cached(player())
    reflected = v.board.index(12) == 56
    w, a, m = (
        (gift.mirror(v), gift.action(old), gift.action(move))
        if reflected
        else (v, old, move)
    )
    if not gift.captures(base.actor, w, a, m):
        return None
    state = previous(base, b, first, h[:k])
    roots = gift.refutations(base, v, old, move, state)
    alternate = gift.refutations(
        base, gift.mirror(v), gift.action(old), gift.action(move), state
    )
    if tuple(sorted(map(gift.square, roots))) != alternate:
        raise ValueError("asymmetric refutation")
    seen = set()
    tokens = tuple(Evidence(v.history).at.values())
    for army in (b, *draws(v, 8, 21011 + k)):
        profile = tuple(army[i] for i in tokens)
        if profile in seen:
            continue
        seen.add(profile)
        for args in unchanged(v, army, first, h[:k]):
            trial = gift.Player(base, nets)
            raw, post = trial.step(*args, state)
            if (
                trial.trial.record is None
                or trial.trial.record[:2] != (k, old)
                or trial.veto != roots
            ):
                raise ValueError("different veto on an equivalent private view")
            if gift.rotate(raw, args[1]) != (old if roots else move):
                raise ValueError("wrong selection")
            if roots and (raw, post) != base.step(*args, state):
                raise ValueError("changed reference state")
        if len(seen) == 3:
            break
    if roots:
        line, score, left, right = games.verified(
            b, first, lambda: (gift.Player(player(), nets), player())
        )
        if line != h or score != y or left[0].veto != roots or right[0].veto != roots:
            raise ValueError("failed to reproduce complete vetoed game")
    return roots, len(seen) - 1


def report(source, result, nets, dev):
    boards = defaultdict(dict)
    counts = Counter()
    for job, row, _ in effect210.rows(source, result, nets):
        (n, f, seat), _, first, _, y = job
        if (f, seat) in boards[n] or first != (seat ^ f):
            raise ValueError("bad perspective")
        data = row["route"]
        z = data["score"]
        after = z
        info = check(job, data, nets)
        if info is not None:
            roots, size = info
            counts["candidates"] += 1
            counts["profiles"] += size
            if roots:
                counts["vetoes"] += 1
                after = y
            print(job[0], data["ply"], roots, size, z, after, flush=True)
        boards[n][f, seat] = [y, z, after]
    if sorted(boards) != list(range(1, 37 if dev else 73)):
        raise ValueError("incomplete games")
    values = effect208.effect(boards)
    return {
        "counts": counts,
        "guard-base": values["five-base"],
        "guard-route": values["five-one"],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("result", type=Path)
    p.add_argument("old", type=Path)
    p.add_argument("new", type=Path)
    p.add_argument("--dev", action="store_true")
    args = p.parse_args()
    games.ev.web.setup()
    src = field210.source(args.source, args.dev)
    models = duel210.weights(args.old, args.new)
    print(json.dumps(report(src, args.result, models, args.dev), sort_keys=True))
