"""Both seat orientations, original plans, paired terminal scores and substitution tests."""

import argparse
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

from junqi.models import delta209 as model
from junqi.models.flag_signal import draws
from junqi.search import delta209 as policy
from junqi.search.evidence import Evidence
from junqi.search.opening_vote import mirror
from scripts import archive204, field208, field209, fresh202
from scripts.branch_audit import unchanged
from scripts.fresh198 import games, player
from scripts.last192 import ending


def source(path, dev):
    seed = field208.SEED if dev else field209.SEED
    return field208.perspectives(path, fresh202.openings(seed))


@lru_cache(maxsize=1)
def weights(path):
    return model.load(path)


def verify(actor, nets, v, old, decision, b, f, h):
    if (
        policy.propose(actor, nets, mirror(v), policy.action(old))
        != decision.reflected()
    ):
        raise ValueError("different reflected decision")
    seen = set()
    profiles = set()
    live = tuple(Evidence(v.history).at.values())
    for army in (b, *draws(v, 6, 20900 + len(h))):
        if tuple(army) in seen:
            continue
        for args in unchanged(v, army, f, h):
            if policy.propose(actor, nets, policy.reconstruct(*args), old) != decision:
                raise ValueError("different decision on equivalent view")
        seen.add(tuple(army))
        profiles.add(tuple(army[i] for i in live))
        if len(profiles) >= 3:
            break
    return len(seen) - 1, len(profiles) - 1


def compare(job, nets, offers, confirm):
    key, b, f, h, y = job
    if not any(d.accepts(confirm) for d in offers.values()):
        return {"score": y, "screen": False}

    def make():
        return policy.Player(player(), nets, confirm=confirm), player()

    line, z, left, right = games.verified(b, f, make)
    change = left[0].change
    if change != right[0].change:
        raise ValueError("seat changed intervention")
    if change is None:
        if line != h or z != y:
            raise ValueError("unexplained change")
        return {"score": y, "screen": True}
    k, old, d = change
    if (
        line[:k] != h[:k]
        or offers.get(k) != d
        or not d.accepts(confirm)
        or old != tuple(h[k][1:3])
        or d.move != tuple(line[k][1:3])
        or old == d.move
    ):
        raise ValueError("wrong fork")
    v = next(v for t, v, _ in archive204.decisions(b, f, h) if t == k)
    boards, profiles = verify(player().actor, nets, v, old, d, b, f, h[:k])
    print(key, confirm, k + 1, old, d.move, y, z, flush=True)
    return {
        "score": z,
        "screen": True,
        "ply": k + 1,
        "old": old,
        "tail": line[k:],
        "end": ending(b, f, line),
        "boards": boards,
        "profiles": profiles,
        **asdict(d),
    }


def run(item):
    job, path = item
    nets = weights(path)
    key, b, f, h, y = job
    # Ignore plans here. Only a full replay can decide whether a change is allowed.
    offers = {}
    for k, v, old in archive204.decisions(b, f, h):
        if d := policy.propose(player().actor, nets, v, old):
            offers[k] = d
    return {
        "key": key,
        "base": y,
        "offers": [{"ply": k + 1, **asdict(d)} for k, d in offers.items()],
        "net": compare(job, nets, offers, False),
        "confirmed": compare(job, nets, offers, True),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("control", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--dev", action="store_true")
    a = p.parse_args()
    games.write(
        a.out, a.workers, run, [(job, a.model) for job in source(a.control, a.dev)]
    )
