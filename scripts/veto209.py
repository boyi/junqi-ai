"""Apply the additional safeguard to one-change policies. Replay every veto."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from junqi.models.flag_signal import draws
from junqi.search import protect209 as p
from junqi.search.opening_vote import mirror
from junqi.search.reflection import action
from scripts import archive204, duel209, effect208, effect209
from scripts.branch_audit import unchanged
from scripts.fresh198 import games, player


def confirm(job, mode, data, nets):
    key, b, f, h, y = job
    k = data["ply"] - 1
    v = next(v for i, v, _ in archive204.decisions(b, f, h) if k == i)
    m = tuple(data["old"])
    veto = p.free_take(v, m)
    if p.free_take(mirror(v), action(m)) != veto:
        raise ValueError("asymmetric protection")
    if not veto:
        return False
    for army in (b, *draws(v, 2, 20931 + k)):
        for args in unchanged(v, army, f, h[:k]):
            if not p.free_take(duel209.policy.reconstruct(*args), m):
                raise ValueError("depends on hidden army")
    line, z, left, right = games.verified(
        b,
        f,
        lambda: (p.Protected(player(), nets, confirm=mode == "confirmed"), player()),
    )
    for trial in (left[0], right[0]):
        if not trial.vetoed or trial.trial.change[:2] != (k, m):
            raise ValueError("unreproduced veto")
    if line != h or z != y:
        raise ValueError("incumbent path not restored")
    print(mode, key, k + 1, m, data["score"], y, flush=True)
    return True


def report(source, results, nets):
    counts = Counter()
    boards = defaultdict(dict)
    for job, r, _ in effect209.rows(source, results):
        (n, f, s), _, first, _, y = job
        if (f, s) in boards[n] or first != (f ^ s):
            raise ValueError("bad seat")
        scores = [y]
        for mode in effect209.MODES:
            data = r[mode]
            veto = (
                "ply" in data and not data["attack"] and confirm(job, mode, data, nets)
            )
            counts[mode] += int(veto)
            scores.append(y if veto else data["score"])
        boards[n][f, s] = scores
    if len(boards) != 36:
        raise ValueError("incomplete batch")
    effects = effect208.effect(boards)
    return {
        "vetoes": counts,
        "protected-base": effects["one-base"],
        "confirmed_protected-base": effects["five-base"],
    }


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("control", type=Path)
    a.add_argument("results", type=Path)
    a.add_argument("network", type=Path)
    a.add_argument("--dev", action="store_true")
    args = a.parse_args()
    src = duel209.source(args.control, args.dev)
    print(json.dumps(report(src, args.results, duel209.weights(args.network))))
