"""Fit the reply student, reserving the end of B for checkpoint selection."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch
from torch.nn.functional import cross_entropy

from junqi.models.continuation import Replies, restore
from junqi.models.policy import encode, load_actor
from junqi.training.storage import save
from scripts.distill_targets import guided
from scripts.distill_teacher import games


def dataset(data, folder):
    seen = set()
    for key in "abc":
        rows = list(games(data / key / "games.jsonl", folder / f"teacher-{key}.jsonl"))
        layouts = {s["board"] for _, s in rows}
        if layouts & seen:
            raise ValueError("overlapping games")
        seen.update(layouts)
        yield rows


def batches(rows, width=96):
    # Keep the two continuations and both colours of a game in the same split.
    buf = []
    for game, row in rows:
        _, positions = guided(game, row)
        buf.extend(positions)
        while len(buf) >= width:
            yield encode_batch(buf[:width])
            del buf[:width]
    if buf:
        yield encode_batch(buf)


def encode_batch(buf):
    views, fast, search, step = zip(*buf, strict=True)
    obs = encode(views, informed=True)
    rank = [v.board[v.actions[k][0]] for v, k in zip(views, search, strict=True)]
    return (
        obs,
        torch.tensor(fast),
        torch.tensor(search),
        torch.tensor(step),
        torch.tensor(rank),
    )


def permitted(x, search):
    return x.mask.gather(1, search[:, None]).squeeze(1)


@torch.no_grad()
def measure(model, inputs):
    counts = Counter()
    for x, fast, search, step, rank in inputs:
        scores = model(x)
        pred = scores.argmax(1)
        live = permitted(x, search)
        counts["masked"] += int((~live).sum())
        counts["unavailable"] += int((~permitted(x, pred)).sum())
        counts["nll"] += cross_entropy(
            scores[live], search[live], reduction="sum"
        ).item()
        for group, where in (
            ("all", step >= 0),
            ("reply", step == 0),
            ("follow", step == 1),
            ("engineer", rank == 1),
            ("bomb", rank == 10),
            ("senior", (rank >= 7) & (rank <= 9)),
        ):
            counts[group] += int(where.sum())
            counts[group + "_old"] += int(((fast == search) & where).sum())
            counts[group + "_new"] += int(((pred == search) & where).sum())
            counts[group + "_rescued"] += int(
                ((pred == search) & (fast != search) & where).sum()
            )
    if not counts["all"] or counts["unavailable"] or counts["masked"] == counts["all"]:
        raise ValueError("invalid reply decisions")
    counts["nll"] /= counts["all"] - counts["masked"]
    return dict(counts)


def train(model, data, folder, out, epochs, holdout, seed):
    if epochs < 1 or holdout < 1 or out.exists():
        raise ValueError("invalid training options or output already exists")
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    policy = load_actor(model).state_dict()
    splits = dataset(data, folder)
    a, b = next(splits), next(splits)
    if len(b) <= holdout:
        raise ValueError("need independent validation games")
    fit = list(batches(a + b[:-holdout]))
    valid = list(batches(b[-holdout:]))
    student = Replies(policy)
    initial = measure(student, valid)
    print(json.dumps({"epoch": 0, "baseline": initial}), flush=True)
    params = [p for p in student.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=0.002, weight_decay=0.01)
    best = None
    for epoch in range(1, epochs + 1):
        student.train()
        for index in torch.randperm(len(fit)).tolist():
            x, _, target, _, _ = fit[index]
            live = permitted(x, target)
            if not live.any():
                continue
            opt.zero_grad(set_to_none=True)
            loss = cross_entropy(student(x)[live], target[live])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            opt.step()
        report = measure(student.eval(), valid)
        print(json.dumps({"epoch": epoch, "valid": report}), flush=True)
        key = (report["all_new"], -report["nll"])
        if best is None or key > best:
            best = key
            save(
                out,
                {
                    "epoch": epoch,
                    "weights": student.learned(),
                    "valid": report,
                    "train_games": len(a) + len(b) - holdout,
                    "holdout": holdout,
                },
            )
    # The whole C group stays outside both optimization and checkpoint selection.
    result = torch.load(out, weights_only=True, map_location="cpu")
    frozen = restore(policy, result["weights"])
    report = measure(frozen, batches(next(splits)))
    print(json.dumps({"chosen": result["epoch"], "test": report}), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("model", "data", "folder", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--holdout", type=int, default=1024)
    p.add_argument("--seed", type=int, default=55111)
    train(**vars(p.parse_args()))
