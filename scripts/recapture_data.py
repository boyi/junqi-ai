"""Validate paired teacher lines and extract the defender's first decision."""

import argparse
from pathlib import Path

import torch

from junqi.models.policy import load_actor
from junqi.models.recapture import groups, options
from junqi.training.storage import records
from scripts.fit_entry_replies import examples
from scripts.sampling_replay import observe


@torch.no_grad()
def batch(actor, pending):
    policy = actor.search.entry_replies
    views = [v for _, v, _, _ in pending]
    scores = policy(*policy.features(actor, views))
    for (key, v, target, branch), logits in zip(pending, scores, strict=True):
        choices, desc, _ = options(v, logits)
        selected = logits[: len(v.actions)].argmax().item()
        assert selected in choices
        yield {
            "key": key,
            "branch": branch,
            "x": desc,
            "greedy": selected,
            "options": choices,
            "label": target,
            "take": target in groups(v)[1],
        }


def extract(actor, path, valid, seen):
    pending = []
    out = []
    for k, row in enumerate(records(path)):
        v = observe(row["view"])
        if v in seen or len(row["moves"]) != 2 or row["moves"][0] == row["moves"][1]:
            raise ValueError("duplicate decision or invalid pair")
        seen.add(v)
        for view, label, ply, branch in examples(actor, row, valid):
            if ply == 2:
                pending.append((k, view, label, branch))
        while len(pending) >= 96:
            out.extend(batch(actor, pending[:96]))
            del pending[:96]
    if pending:
        out.extend(batch(actor, pending))
    return out


def run(model, folder, out):
    torch.set_num_threads(1)
    actor = load_actor(model)
    out.mkdir()
    seen = set()
    for name in ("train", "valid"):
        data = extract(actor, folder / (name + ".jsonl"), name == "valid", seen)
        with (out / (name + ".pt")).open("xb") as stream:
            torch.save(data, stream)
        print(
            name,
            len(seen),
            len(data),
            sum(r["x"] is not None for r in data),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("model", "folder", "out"):
        p.add_argument(name, type=Path)
    run(**vars(p.parse_args()))
