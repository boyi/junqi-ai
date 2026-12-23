"""Train an information-set action value from paired terminal returns."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from junqi.models.policy import load_actor
from junqi.search.evidence import Evidence, ORIGINS, combat
from junqi.search.guard import Guard
from junqi.search.returns import ReturnNet, outcomes
from junqi.training.branches import check_game, decision
from junqi.training.rerank import report
from junqi.training.storage import records, save


def examples(search, games, pairs):
    games = list(records(games))
    for rec in games:
        check_game(rec)
    for pair in records(pairs):
        i, ply = pair["game"] - 1, pair["ply"]
        if not 0 <= i < len(games) or games[i]["game"] != i + 1:
            raise ValueError("bad game index")
        rec = games[i]
        if not 0 <= ply < len(rec["events"]):
            raise ValueError("bad prefix length")
        v = decision(rec, ply)
        actions = [tuple(a) for a in pair["actions"]]
        scores = pair["scores"]
        if len(actions) != 2 or len(set(actions)) != 2 or not set(actions) <= set(v.actions):
            raise ValueError("two distinct legal actions required")
        if len(scores) != 2 or not set(scores) <= {0, 0.5, 1}:
            raise ValueError("two terminal returns required")
        e = Evidence(v.history)
        guard = Guard(v, e)
        pred = search.distribution(e, v.history).tolist()
        rows = dict(zip(ORIGINS, pred, strict=True))
        cells = {cell: rows[t] for cell, t in e.at.items()}
        risk = guard.exposure(v, cells)
        x = outcomes(v, cells, guard, risk, actions)
        # This auxiliary label only selects the output to train. A surviving
        # enemy token carries its original identity throughout the prefix.
        side = rec["first"] ^ (ply % 2)
        labels = []
        for src, dst in actions:
            if dst in e.at:
                token = e.at[dst]
                enemy = abs(rec["initial"][59 - token if side else token])
                if enemy not in guard.known[dst]:
                    raise ValueError("incompatible label")
                labels.append(combat(v.board[src], enemy))
            else:
                labels.append(0)
        yield *x, np.array(labels), np.float32(scores), i % 16 == 0


def dataset(base, sources):
    actor = load_actor(base)
    search = getattr(actor, "search", None)
    if not search or not search.guarded or not search.coverage or search.joint is not None:
        raise ValueError("expected a coverage model with marginal rank estimates")
    rows = []
    for games, pairs in sources:
        rows.extend(examples(search, games, pairs))
        print("pairs", len(rows), flush=True)
    if not rows:
        raise ValueError("no pairs")
    return [torch.from_numpy(np.stack(col)) for col in zip(*rows)]


def fit(base, data, out, epochs=12, seed=1502):
    if out.exists() or epochs < 1:
        raise ValueError("choose a new directory and positive epoch count")
    board, ends, risk, mass, labels, scores, valid = data
    train = (~valid).nonzero().flatten()
    test = valid.nonzero().flatten()
    if not len(train) or not len(test):
        raise ValueError("training and validation required")
    out.mkdir(parents=True)
    torch.set_num_threads(3)
    torch.manual_seed(seed)
    net = ReturnNet()
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    best, log = float("inf"), []

    def forward(ids):
        return net(board[ids], ends[ids], risk[ids], mass[ids])

    for epoch in range(1, epochs + 1):
        net.train()
        for ids in train[torch.randperm(len(train))].split(256):
            q, values = forward(ids)
            observed = values.gather(-1, labels[ids, :, None]).squeeze(-1)
            error = q - scores[ids]
            loss = (error[:, 0] - error[:, 1]).square().mean()
            loss += (observed - scores[ids]).square().mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1)
            opt.step()
        net.eval()
        with torch.no_grad():
            q = torch.cat([forward(ids)[0] for ids in test.split(256)])
            row = dict(epoch=epoch, **report(q, scores[test]))
        log.append(row)
        print(row, flush=True)
        if row["mse"] < best:
            best = row["mse"]
            payload = torch.load(base, map_location="cpu", weights_only=True)
            save(out / "odds.pt", payload | dict(exchange_odds=True))
            payload.update(returns=net.state_dict(), returns_epoch=epoch)
            save(out / "value.pt", payload)
            save(out / "actor.pt", payload | dict(exchange_odds=True))
    (out / "metrics.json").write_text(json.dumps(log, indent=2))
    return log


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--source", nargs=2, action="append", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=12)
    args = p.parse_args()
    torch.set_num_threads(1)
    fit(args.base, dataset(args.base, args.source), args.out, args.epochs)
