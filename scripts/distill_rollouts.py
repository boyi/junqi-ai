"""Re-evaluate paired 044 features using a frozen reply student, before fitting."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from junqi.models.continuation import restore
from junqi.training.storage import append, records
from scripts import advantage_train
from scripts.distill_teacher import games
from scripts.fit_advantage import fit


def init(base, student):
    advantage_train.init(base)
    actor = advantage_train.actor
    payload = torch.load(student, map_location="cpu", weights_only=True)
    actor.search.replies = restore(actor.state_dict(), payload["weights"])


def extract(job):
    game, row = job
    pair = advantage_train.candidate(game, row["ply"] - 1, "check" in row)
    if not pair:
        raise ValueError("missing original decision")
    item, _ = pair
    if item["board"] != row["board"] or item["actions"] != tuple(
        map(tuple, row["actions"])
    ):
        raise ValueError("mismatched decision")
    for field in ("x", "check"):
        if field in row and item[field][:16] != row[field][:16]:
            raise ValueError("changed pre-reply feature")
    return item


def with_scores(item, reference):
    if item["board"] != reference["board"] or item["game"] != reference["game"]:
        raise ValueError("mismatched scores")
    return dict(item, scores=reference["scores"])


def run(base, student, data, folder, out, workers):
    out.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(
        workers, initializer=init, initargs=(base, student)
    ) as pool:
        for key in "abc":
            pairs = list(games(data / key / "games.jsonl", folder / f"{key}.jsonl"))
            labels = records(folder / f"guided-{key}.jsonl")
            features = pool.map(extract, pairs, chunksize=16)
            for i, ((_, row), label, item) in enumerate(
                zip(pairs, labels, features, strict=True), 1
            ):
                # The same decisions are evaluated in a two-by-two ablation.
                append(out / f"both-{key}.jsonl", [with_scores(item, label)])
                append(out / f"student-{key}.jsonl", [with_scores(item, row)])
                append(out / f"targets-{key}.jsonl", [with_scores(row, label)])
                if i % 512 == 0 or i == len(pairs):
                    print(key, i, len(pairs), flush=True)
    for name in ("both", "student", "targets"):
        a, b, c = [out / f"{name}-{k}.jsonl" for k in "abc"]
        report = fit([a, b], c)
        (out / f"{name}.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("base", "student", "data", "folder", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--workers", type=int, default=5)
    run(**vars(p.parse_args()))
