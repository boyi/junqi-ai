"""Holdout report. Check the one-choice full games against the paired data."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from junqi.models.assault import restore
from scripts.assault_arena import fingerprint, summary
from scripts.fit_assault import preference, read, report


def check(row, result, predictions):
    """Reconcile one initiative with its recorded first opportunity, if any."""
    if (
        result["setup"] != fingerprint(row["board"])
        or tuple(result["families"]) != tuple(row["families"])
        or result["n"] != row["n"]
    ):
        raise ValueError("different boards or families")
    control, once, multiple = result["outcomes"]
    if (
        control[2]
        or len(once[2]) > 1
        or len(multiple[2]) > 3
        or multiple[2][:1] != once[2]
    ):
        raise ValueError("wrong intervention count")
    for case, change in zip(row["cases"], predictions, strict=True):
        if case["side"] == 0 and case["first"] == result["first"]:
            expected = case["other"] if change else case["attack"]
            if (
                control[0] != case["attack"]
                or once[0] != expected
                or once[2] != [[case["t"], change]]
            ):
                raise ValueError("paired case disagrees with full game")
            return
    if control != once or control != multiple:
        raise ValueError("unexpected change without an opportunity")


def intervals(x, y, groups, n, policy, direct):
    """Retain both seats and initiatives when resampling an opening pair."""
    chosen = preference(y, policy(x)[0] > 0)
    diffs = [chosen - y[:, 0], chosen - preference(y, x[:, 0] > 0.5)]
    if direct is not None:
        diffs.append(preference(y, direct(x)[0] > 0) - chosen)
    totals = np.zeros((n, len(diffs) + 1))
    np.add.at(
        totals,
        groups.numpy(),
        torch.stack([torch.ones_like(chosen), *diffs], 1).numpy(),
    )
    rng = np.random.default_rng(12324)
    rates = []
    for _ in range(100):
        samples = totals[rng.integers(n, size=(100, n))].sum(1)
        live = samples[samples[:, 0] > 0]
        rates.append(live[:, 1:] / live[:, :1])
    bounds = np.quantile(np.concatenate(rates), [0.025, 0.975], axis=0)
    print("95% learned-attack, learned-mine, optional direct-learned", bounds.round(6))


@torch.no_grad()
def run(net, samples, games, direct):
    torch.set_num_threads(1)
    data = read([samples], "test", set())
    policy = restore(json.loads(net.read_text()))
    report(policy, data)
    if direct:
        print("without contact supervision")
        direct = restore(json.loads(direct.read_text()))
        report(direct, data, direct=True)
    with samples.open() as f:
        intervals(data[0], data[1], data[3], sum(1 for _ in f), policy, direct)
    if games:
        rows = list(map(json.loads, games.read_text().splitlines()))
        summary(rows)
        pred = (policy(data[0])[0] > 0).tolist()
        offset = 0
        with samples.open() as f:
            for row, a, b in zip(
                map(json.loads, f), rows[::2], rows[1::2], strict=True
            ):
                end = offset + len(row["cases"])
                for item in (a, b):
                    check(row, item, pred[offset:end])
                offset = end
        print("matched", len(rows), "games")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("net", type=Path)
    p.add_argument("samples", type=Path)
    p.add_argument("--games", type=Path)
    p.add_argument("--direct", type=Path)
    run(**vars(p.parse_args()))
