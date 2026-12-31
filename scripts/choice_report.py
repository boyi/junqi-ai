"""Measure predictions before real high-officer contacts on reserved half-boards."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from junqi.envs.game import Memory, private_setup, replay, rotate
from junqi.models import choice_belief, shield
from junqi.models.inaction import evidence
from junqi.models.policy import load_actor
from junqi.search.evidence import Evidence
from junqi.search.joint import MINES
from junqi.search.mine_risk import engineers
from junqi.search.posterior import domains, layouts
from junqi.training.storage import records
from scripts.after_rows import grouped
from scripts.crossed_pairs import boards
from scripts.inventory_report import predict
from scripts.posterior_examples import chunks
from scripts.shield_data import label

NAMES = ("118-sequence", "118-contact", "prior", "likelihood", "077", "ablation", "119")


def setup(base, reference, control, candidate):
    global models
    torch.set_num_threads(1)
    full = choice_belief.load(candidate)
    blank = choice_belief.load(control)
    if full[2] or not blank[2] or not torch.equal(full[1].prior, blank[1].prior):
        raise ValueError("mismatched comparison")
    nets = shield.restore(torch.load(reference, map_location="cpu", weights_only=True))
    models = (load_actor(base).search, nets, blank, full)


@torch.no_grad()
def forecast(v, move):
    search, ref, blank, full = models
    stats = predict(search, v, move)
    if stats is None:
        return None
    valid = layouts(domains(Evidence(v.history, stable_sampling=True)))
    ids = list(valid)
    prior = full[1].prior.double()
    ll, summary = evidence(full[0], v.history)
    features, mask = shield.encode(v.history)
    x = torch.cat((features, summary), 1)
    ratio = (ll - ll[mask].max()).masked_fill(~mask, 0).float()
    scores = full[1](x[None], mask[None], ratio[None])[0].double()
    qs = torch.stack(
        [
            prior[ids].softmax(0),
            (prior + ll)[ids].softmax(0),
            shield.distribution(ref, v.history)[ids],
            choice_belief.distribution(blank, v.history)[ids],
            scores[ids].softmax(0),
        ]
    )
    if not torch.isfinite(qs).all() or not torch.allclose(
        qs.sum(1), torch.ones(len(qs), dtype=qs.dtype)
    ):
        raise ArithmeticError("invalid posterior")
    estimates = [stats[1], stats[3], *(qs @ MINES[ids, move[1]].double()).tolist()]
    return estimates, ids, qs


def score(row):
    b = row["initial"]
    memories = [Memory(private_setup(b, p), p, row["first"]) for p in (0, 1)]
    for ply, event in enumerate(row["events"]):
        p, i, j = event[:3]
        m = memories[p]
        move = rotate((i, j), p)
        if (
            move[1] < 10
            and 7 <= m.board[i] <= 9
            and m.board[j] == -13
            and not m.moved[j]
        ):
            v = m.decision()
            pred = forecast(v, move)
            if pred is not None:
                estimates, ids, qs = pred
                direct = bool(engineers(v, move[1]))
                # The referee only attaches the target after all forecasts.
                actual = label(b, p)
                nll = -qs[:, ids.index(actual)].log()
                yield [
                    p,
                    ply,
                    list(move),
                    direct,
                    int(MINES[actual, move[1]]),
                    estimates,
                    nll.tolist(),
                ]
        for m in memories:
            m.push(event)


def measure(job):
    n, group = job
    return [
        n,
        group["key"],
        [[f, obs] for f, r in enumerate(group["pair"]) for obs in score(r)],
    ]


def validation(paths):
    n = 0
    for path in paths:
        for batch in chunks(records(path), (8,)):
            for r in batch:
                replay(r)
                yield n, {"key": [path.parent.name] * 2, "pair": [r]}
                n += 1


def crossed(paths, seed, blocks):
    (folder,) = paths
    for n, (red, black, i, j, board) in enumerate(boards(seed, blocks)):
        path = folder / f"{i:03}" / f"{j:03}.jsonl"
        pair = list(records(path))
        for first, row in zip((0, 1), pair, strict=True):
            if (
                row["initial"] != board
                or row["first"] != first
                or row["players"] != ["base", "base"]
            ):
                raise ValueError("unexpected control")
            replay(row)
        yield n, {"key": [red, black, i, j], "pair": pair}


def paired(groups, direct=False):
    """Paired Brier difference, clustering both initiatives and sides together."""
    sums = []
    for group in groups:
        gaps = []
        for _, row in group:
            if not direct or row[3]:
                y, p = row[4:6]
                gaps.append((p[-1] - y) ** 2 - (p[-2] - y) ** 2)
        sums.append((len(gaps), sum(gaps)))
    if len(sums) < 2:
        return None
    sizes, gaps = np.asarray(sums).T
    count = sizes.sum()
    if not count or np.count_nonzero(sizes) < 2:
        return None
    mean = gaps.sum() / count
    se = (gaps - sizes * mean).std(ddof=1) * len(sums) ** 0.5 / count
    return {
        "active_groups": int(np.count_nonzero(sizes)),
        "delta": float(mean),
        "se": float(se),
    }


def report(rows):
    if not rows:
        return {"n": 0}
    y, probs, nll = zip(*[(r[-3], r[-2], r[-1]) for r in rows], strict=True)
    err = (np.asarray(probs) - np.asarray(y)[:, None]) ** 2
    return {
        "n": len(rows),
        "mines": sum(y),
        "brier": err.mean(0).round(5).tolist(),
        "nll": np.mean(nll, axis=0).round(5).tolist(),
    }


def run(
    base,
    reference,
    control,
    candidate,
    paths,
    output,
    workers,
    valid=False,
    crossed_seed=None,
    blocks=8,
):
    if crossed_seed is not None:
        jobs = crossed(paths, crossed_seed, blocks)
    else:
        jobs = validation(paths) if valid else grouped(paths)
    clusters = []
    args = (base, reference, control, candidate)
    groups = {}
    total = []
    with (
        output.open("x") as file,
        ProcessPoolExecutor(workers, initializer=setup, initargs=args) as pool,
    ):
        for n, key, results in pool.map(measure, jobs, chunksize=8):
            print(
                json.dumps([n, key, results], separators=(",", ":"), allow_nan=False),
                file=file,
            )
            clusters.append(results)
            for _, row in results:
                total.append(row)
                groups.setdefault(key[1 - row[0]], []).append(row)
            if (n + 1) % 512 == 0:
                file.flush()
                print(n + 1, flush=True)
    if not total:
        raise ValueError("no contacts")
    print(NAMES, "joint NLL begins at prior")
    print("all", report(total))
    print("engineer", report([r for r in total if r[3]]))
    print("119 minus ablation", paired(clusters), "engineer", paired(clusters, True))
    for name, rows in sorted(groups.items()):
        print(name, report(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("base", "reference", "control", "candidate", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--blocks", type=int, default=8)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--valid", action="store_true")
    group.add_argument("--crossed-seed", type=int)
    run(**vars(parser.parse_args()))
