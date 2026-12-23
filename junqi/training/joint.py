"""Fit a structured flag/mine posterior on frozen self-play observations."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import torch
from torch.nn import functional as F

from junqi.models.policy import load_actor
from junqi.search.joint import CODES, INDICATORS, design
from junqi.search.train import samples


def targets(labels):
    """Convert zero-based rank labels to a single layout ID per example."""
    code = torch.where(labels[:, :10] >= 10, labels[:, :10] - 9, 0)
    ids = (F.one_hot(code, 3).float().flatten(1) @ INDICATORS.T).argmax(1)
    if not torch.equal(CODES[ids], code):
        raise ValueError("invalid flag or mine placement")
    return ids


def examples(tokens, labels, raw, ids):
    x, ok = design(raw[ids], tokens[ids, :, 4:])
    y = targets(labels[ids])
    if not ok.gather(1, y[:, None]).all():
        raise ValueError("observations exclude a training label")
    return x, ok, y


def fit(x, ok, y):
    w = torch.zeros(x.size(-1), requires_grad=True)
    opt = torch.optim.LBFGS([w], max_iter=54, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        scores = (x @ w).masked_fill(~ok, -torch.inf)
        loss = F.cross_entropy(scores, y) + 0.0001 * w.square().sum()
        loss.backward()
        return loss

    opt.step(closure)
    if not torch.isfinite(w).all():
        raise ValueError("non-finite coefficients")
    return w.detach()


def calibrate(ranks, tokens, labels, valid):
    # Same validation games as the frozen rank model. Thin training positions only.
    ids = torch.arange(0, len(tokens), 4)
    ids = ids[~valid[ids]]
    if not len(ids) or not valid.any():
        raise ValueError("need separate training and validation games")
    with torch.no_grad():
        raw = torch.cat([ranks(b.long()).softmax(-1) for b in tokens.split(2048)])
    w = fit(*examples(tokens, labels, raw, ids))
    x, ok, y = examples(tokens, labels, raw, valid)
    logits = (x @ w).masked_fill(~ok, -torch.inf)
    post = (logits.softmax(1) @ INDICATORS).reshape(-1, 10, 3)
    report = dict(train=len(ids), validation=len(y), layout_nll=F.cross_entropy(logits, y).item())
    t = tokens[valid, :10]
    for name, r in (("mine", 10), ("flag", 11)):
        mask = (t[:, :, 1] != 60) & (t[:, :, 4 + r] > 0) & (t[:, :, 4:].sum(-1) > 1)
        truth = (labels[valid, :10][mask] == r).float()
        row = dict(n=len(truth))
        if len(truth):
            for model, pred in (("base", raw[valid, :10, r]), ("joint", post[:, :, r - 9])):
                row[model] = (pred[mask] - truth).square().mean().item()
        report[name] = row
    return w.tolist(), report


def train(games, out):
    if out.exists():
        raise ValueError("choose a new output directory")
    torch.set_num_threads(3)
    base = Path(__file__).resolve().parents[1] / "web" / "coverage.json"
    actor = load_actor(base)
    _, _, tokens, labels, valid = samples(games, 505)
    weights, report = calibrate(actor.search.ranks, tokens, labels, valid)
    spec = json.loads(base.read_text())
    data = base.with_name("tactic010.pt").read_bytes()
    if spec["kind"] != "coverage" or sha256(data).hexdigest() != spec["sha256"]:
        raise ValueError("wrong base model")
    spec.update(kind="joint", joint=weights)
    out.mkdir(parents=True)
    (out / "tactic010.pt").write_bytes(data)
    (out / "joint.json").write_text(json.dumps(spec, indent=2) + "\n")
    (out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--games", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    train(**vars(p.parse_args()))
