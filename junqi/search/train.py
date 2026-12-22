"""Train the search models from a frozen policy's self-play on the train split."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
from random import Random

import numpy as np
import torch
from torch.nn import functional as F

from junqi._engine import Game
from junqi.envs.game import Memory, bucket, private_setup
from junqi.search.evidence import Evidence, ORIGINS
from junqi.search.networks import Ranks, Value
from junqi.training.storage import records, save


def samples(path, seed):
    rng = Random(seed)
    boards, outcomes, clues, labels, groups = [], [], [], [], []
    for idx, rec in enumerate(records(path)):
        b, first = rec["initial"], rec["first"]
        if bucket(b[30:]) >= 8 or bucket([-x for x in b[:30][::-1]]) >= 8:
            raise ValueError("non-training layout in training data")
        g = Game(b, first)
        memories = [Memory(private_setup(b, p), p, first) for p in (0, 1)]
        winner = rec["result"][0]
        start = rng.randrange(3)
        for k, event in enumerate(rec["events"]):
            if k % 3 == start:
                p = rng.randrange(2)
                # True ranks supply offline labels, never the identity model inputs.
                e = Evidence(memories[p].history)
                target = [abs(b[59 - i if p else i]) for i in ORIGINS]
                if any(r not in e.options[i] for r, i in zip(target, ORIGINS)):
                    raise ValueError(f"true rank excluded in game {idx} at {k}")
                clues.append(np.asarray(e.features(), dtype=np.int8))
                labels.append(target)
                board = g.get_global_state()[0]
                if p:
                    board = [-x for x in reversed(board)]
                boards.append(board + [1 if p == event[0] else -1])
                outcomes.append(0.5 if winner == 2 else float(p == winner))
                groups.append(idx % 16 == 0)
            if g.step(tuple(event[1:3])) != event:
                raise ValueError("inconsistent event")
            for m in memories:
                m.push(event)
        if list(g.result()) != rec["result"]:
            raise ValueError("inconsistent result")
    return (
        torch.tensor(boards),
        torch.tensor(outcomes),
        torch.from_numpy(np.stack(clues)),
        torch.tensor(labels) - 1,
        torch.tensor(groups),
    )


def train(policy, games, out, epochs=9, seed=505):
    if out.exists() or epochs < 1:
        raise ValueError("choose a new output folder and positive epoch count")
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    payload = torch.load(policy, weights_only=True, map_location="cpu")
    if payload["kind"] != "informed":
        raise ValueError("expected a TACTIC-004 policy")
    boards, results, tokens, labels, valid = samples(games, seed)
    train_ids = (~valid).nonzero().flatten()
    if not len(train_ids) or not valid.any():
        raise ValueError("need separate training and validation games")
    print("positions", len(train_ids), "held out", int(valid.sum()), flush=True)
    value, ranks = Value(), Ranks()
    opt = torch.optim.AdamW([*value.parameters(), *ranks.parameters()], lr=0.003)
    out.mkdir(parents=True)
    best, metrics = {}, []
    weights = dict(kind="search", actor=payload["actor"])
    for epoch in range(epochs):
        value.train()
        ranks.train()
        for ids in train_ids[torch.randperm(len(train_ids))].split(512):
            x = boards[ids]
            # Reflect the board horizontally without changing the player to act.
            if torch.rand(()) < 0.5:
                x[:, :60] = x[:, :60].reshape(-1, 12, 5).flip(2).flatten(1)
            v = F.binary_cross_entropy_with_logits(value(x), results[ids])
            pred = ranks(tokens[ids].long())
            r = F.cross_entropy(pred.flatten(0, 1), labels[ids].flatten())
            opt.zero_grad(set_to_none=True)
            (r + v).backward()
            opt.step()
        ranks.eval()
        value.eval()
        with torch.no_grad():
            wl = F.binary_cross_entropy_with_logits(value(boards[valid]), results[valid]).item()
            t = tokens[valid].long()
            pred = ranks(t)
            rl = F.cross_entropy(pred.flatten(0, 1), labels[valid].flatten()).item()
            uncertain = (t[..., 1] != 60) & (t[..., 4:].sum(-1) > 1)
            acc = (pred.argmax(-1)[uncertain] == labels[valid][uncertain]).float().mean().item()
        row = dict(epoch=epoch + 1, value_loss=wl, rank_loss=rl, live_accuracy=acc)
        print(row, flush=True)
        metrics.append(row)
        for name, network, loss in (("value", value, wl), ("ranks", ranks, rl)):
            if loss < best.get(name, float("inf")):
                best[name] = loss
                weights[name] = deepcopy(network.state_dict())
                weights[name + "_epoch"] = epoch + 1
    save(out / "actor.pt", weights)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("policy", "games", "out"):
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--epochs", type=int, default=9)
    p.add_argument("--seed", type=int, default=505)
    train(**vars(p.parse_args()))
