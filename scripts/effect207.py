"""Check terminal forecasts against complete controls and against actual interventions."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from junqi.models.clock207 import predict, read
from junqi.models.flag_signal import draws
from junqi.models.race207 import Position
from junqi.search import race207 as rule
from junqi.search.evidence import Evidence
from scripts import archive204, duel207, field207, fresh206
from scripts.last192 import ending
from scripts.race_data207 import targets


def bootstrap(diff, blocks, n):
    mass = np.bincount(blocks, weights=diff, minlength=n)
    size = np.bincount(blocks, minlength=n)
    if len(size) != n or not len(diff):
        raise ValueError("bad group")
    draws = np.random.default_rng(207).integers(n, size=(10000, n))
    totals = size[draws].sum(1)
    effects = mass[draws].sum(1)[totals > 0] / totals[totals > 0]
    return float(np.mean(diff)), np.quantile(effects, [0.025, 0.975])


def paired(a, models):
    # The two starting orders share a board and all decisions within it.
    if not torch.equal(a[:, 0], a[:, 0].long().float()) or (a[:, 0] < 0).any():
        raise ValueError("not a game index")
    errors = []
    for name in ("score", "joint"):
        end, _ = predict(models[name], a[:, 4:])
        p = end.mean(0)
        label = a[:, 2].long()
        nll = -p[torch.arange(len(a)), label].clamp_min(1e-12).log()
        brier = (p - torch.nn.functional.one_hot(label, num_classes=3)).square().sum(1)
        errors.append(torch.stack([nll, brier], 1))
    for metric, x in zip(("CE", "Brier"), (errors[1] - errors[0]).T, strict=True):
        print(metric, *bootstrap(x.numpy(), a[:, 0].long().numpy() // 2, 72))


def summary(models, data, path):
    with path.open() as stream:
        pairs = list(zip(data, map(json.loads, stream), strict=True))
    sums = Counter()
    by_origin = Counter()
    for (key, b, f, h, y), r in pairs:
        if "ply" not in r:
            continue
        k = r["ply"] - 1
        new = tuple(r["offer"]["move"])
        _, v, old = next(q for q in archive204.decisions(b, f, h) if q[0] == k)
        choice = rule.choose(v, old, models["joint"])
        if not choice or choice.move != new:
            raise ValueError("impossible recorded proposal")
        duel207.confirm(v, old, choice, b, f, h[:k], models["joint"], True)
        worlds = {tuple(a) for a in [b, *draws(v, 2, 20700 + k)]}
        live = tuple(Evidence(v.history).at.values())
        profiles = {tuple(a[i] for i in live) for a in worlds}
        sums["alternative_openings"] += len(worlds) - 1
        sums["changed_live_ranks"] += int(len(profiles) > 1)
        q = Position(v)
        rows = [q.row(m) for m in (old, new)]
        z = r["score"]
        before = targets(y, ending(b, f, h), len(h) - k - 1)[1]
        after = targets(z, r["end"], len(r["tail"]) - 1)[1]
        sums["count"] += 1
        sums["actual"] += z - y
        sums["attack"] += int(after > 2) - int(before > 2)
        sums["defence"] += int(before < 2) - int(after < 2)
        for name, nets in models.items():
            end, _ = predict(nets, rows)
            value = end[:, :, 2] + end[:, :, 1] * 0.5
            delta = float((value[:, 1] - value[:, 0]).mean())
            sums[name] += delta
            if name == "joint":
                if abs(delta - r["offer"]["expected"]) > 1e-5:
                    raise ValueError("different model")
                sums["pred_attack"] += r["offer"]["attack"]
                sums["pred_defence"] += r["offer"]["defence"]
        origin = "engineer" if v.board[new[0]] == 1 else "other"
        by_origin[origin, y, z] += 1
    print("changed only", dict(sums))
    print("diagnostic split", by_origin)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("results", type=Path)
    p.add_argument("models", type=Path)
    p.add_argument("--test-rows", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    models = {name: read(args.models / (name + ".pt")) for name in ("score", "joint")}
    if args.test_rows:
        data = list(field207.read(args.source))
        a = torch.from_numpy(np.load(args.test_rows, allow_pickle=False))
        paired(a, models)
    else:
        data = list(fresh206.read(args.source))
    duel207.report(data, args.results)
    summary(models, data, args.results)
