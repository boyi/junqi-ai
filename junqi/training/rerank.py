"""Learn move differences from paired self-play terminal returns."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from junqi.models.policy import load_actor
from junqi.search.evidence import ORIGINS, Evidence
from junqi.search.guard import Guard
from junqi.search.rerank import MoveNet, inputs
from junqi.training.branches import check_game, decision
from junqi.training.storage import records, save

BASE = Path(__file__).resolve().parents[1] / "web/tactic010.pt"


@torch.no_grad()
def features(actor, v, actions):
    e = Evidence(v.history)
    pred = actor.search.ranks(torch.tensor([e.features()]))[0].softmax(-1).tolist()
    rows = dict(zip(ORIGINS, pred, strict=True))
    cells = {x: rows[t] for x, t in e.at.items()}
    guard = Guard(v, e)
    risks = guard.exposure(v, cells)
    return inputs(v, cells, risks, actions)


def dataset(games, pairs):
    games = list(records(games))
    for game in games:
        check_game(game)
    actor = load_actor(BASE)
    rows = []
    for pair in records(pairs):
        i = pair["game"] - 1
        ply = pair["ply"]
        if (
            not 0 <= i < len(games)
            or games[i]["game"] != i + 1
            or not 0 <= ply < len(games[i]["events"])
        ):
            raise ValueError("invalid training prefix")
        v = decision(games[i], ply)
        actions = [tuple(a) for a in pair["actions"]]
        if len(actions) != 2 or len(set(actions)) != 2 or not set(actions) <= set(v.actions):
            raise ValueError("expected two legal moves")
        # Keep whole games together, aligned with the frozen rank network split.
        rows.append((*features(actor, v, actions), np.float32(pair["scores"]), i % 16 == 0))
    if not rows:
        raise ValueError("empty branch dataset")
    return [torch.from_numpy(np.stack(col)) for col in zip(*rows)]


def report(q, scores):
    gap = q[:, 0] - q[:, 1]
    diff = scores[:, 0] - scores[:, 1]
    return {
        "n": len(gap),
        "mse": float((gap - diff).square().mean()),
        "baseline_mse": float(diff.square().mean()),
        "original": float(scores[:, 0].mean()),
        "selected": float(torch.where(gap >= 0, scores[:, 0], scores[:, 1]).mean()),
        "changed": int((gap < 0).sum()),
    }


def train(games, pairs, out, epochs=8, seed=1109):
    if out.exists() or epochs < 1:
        raise ValueError("expected new directory and positive epoch count")
    out.mkdir(parents=True)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    board, actions, risks, scores, valid = dataset(games, pairs)
    idx = (~valid).nonzero().flatten()
    if not len(idx) or not valid.any():
        raise ValueError("need both training and validation games")
    model = MoveNet()
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    best, log = float("inf"), []
    print("pairs", len(scores), "training", len(idx), flush=True)
    torch.set_num_threads(3)
    for epoch in range(1, epochs + 1):
        model.train()
        for ids in idx[torch.randperm(len(idx))].split(128):
            q, value = model(board[ids], actions[ids], risks[ids])
            target = scores[ids]
            residual = q - target
            loss = (residual[:, 0] - residual[:, 1]).square().mean()
            loss += (value.sigmoid() - target.mean(1)).square().mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
            opt.step()
        model.eval()
        with torch.no_grad():
            q = torch.cat(
                [
                    model(board[k], actions[k], risks[k])[0]
                    for k in valid.nonzero().flatten().split(128)
                ]
            )
            row = dict(epoch=epoch, risk=float(model.risk), **report(q, scores[valid]))
        print(row, flush=True)
        log.append(row)
        if row["mse"] < best:
            best = row["mse"]
            payload = torch.load(BASE, weights_only=True, map_location="cpu")
            payload.update(intercept=True, reranker=model.state_dict(), rerank_epoch=epoch)
            save(out / "actor.pt", payload)
    (out / "metrics.json").write_text(json.dumps(log, indent=2))
    return log


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("games", "pairs", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--seed", type=int, default=1109)
    train(**vars(p.parse_args()))
