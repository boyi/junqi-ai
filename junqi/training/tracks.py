"""Fit residual rank logits on training games, with a no-history control."""

import argparse
import json
from pathlib import Path
from random import Random

import torch
from torch.nn import functional as F

from junqi.envs.game import Memory, bucket, private_setup, replay
from junqi.models.policy import load_actor
from junqi.search.evidence import Evidence, ORIGINS
from junqi.search.tracks import Tracks, trace
from junqi.training.storage import records, save

WEB = Path(__file__).resolve().parents[1] / "web"


def samples(files, seed=1402):
    rng = Random(seed)
    features, events, labels, valid = [], [], [], []
    for path in files:
        for index, rec in enumerate(records(path)):
            board = rec["initial"]
            if bucket(board[30:]) >= 8 or bucket([-x for x in board[:30][::-1]]) >= 8:
                raise ValueError("non-training layout")
            replay(rec)
            memories = [Memory(private_setup(board, p), p, rec["first"]) for p in (0, 1)]
            offset = rng.randrange(9)
            for ply, ev in enumerate(rec["events"]):
                if ply % 9 == offset:
                    p = ev[0]
                    history = memories[p].history
                    e = Evidence(history)
                    features.append(e.features())
                    events.append(torch.tensor(trace(history), dtype=torch.int8).reshape(-1, 7))
                    y = [abs(board[59 - i if p else i]) for i in ORIGINS]
                    if any(r not in e.options[t] for r, t in zip(y, ORIGINS)):
                        raise ValueError("incompatible label")
                    labels.append(y)
                    valid.append(index % 16 == 0)
                for m in memories:
                    m.push(ev)
    if not any(valid) or all(valid):
        raise ValueError("need training and validation games")
    return (
        torch.tensor(features, dtype=torch.int8),
        events,
        torch.tensor(labels) - 1,
        torch.tensor(valid),
    )


def metrics(tokens, y, logits):
    live = (tokens[..., 1] != 60) & (tokens[..., 4:].sum(-1) > 1)
    moved = live & (tokens[..., 2] > 0)
    result = {}
    for name, mask in (("live", live), ("moved", moved)):
        if mask.any():
            result[name] = dict(
                n=int(mask.sum()),
                nll=F.cross_entropy(logits[mask], y[mask]).item(),
                acc=(logits[mask].argmax(1) == y[mask]).float().mean().item(),
            )
    return result


def fit(data, out, epochs=10, seed=1403):
    if out.exists() or epochs < 1:
        raise ValueError("use a new output directory and a positive epoch count")
    out.mkdir(parents=True)
    torch.set_num_threads(3)
    tokens, events, y, valid = data
    model = load_actor(WEB / "coverage.json")
    with torch.no_grad():
        base = torch.cat([model.search.ranks(t.long()) for t in tokens.split(2048)])
    print("baseline", metrics(tokens[valid], y[valid], base[valid]), flush=True)
    log = {}
    lengths = torch.tensor([len(e) for e in events])

    # Shuffle within similarly sized batches so right padding stays small.
    def batches(mask, shuffle):
        ids = mask.nonzero().flatten()
        if shuffle:
            ids = ids[torch.randperm(len(ids))]
        groups = ids[(lengths[ids] // 16).argsort(stable=True)].split(256)
        order = torch.randperm(len(groups)).tolist() if shuffle else range(len(groups))
        for k in order:
            yield groups[k]

    for name in ("history", "control"):
        torch.manual_seed(seed)
        net = Tracks()
        opt = torch.optim.AdamW(net.parameters(), lr=0.003)
        log[name] = []
        best = float("inf")

        def predict(ids):
            actions = None
            if name == "history":
                actions = torch.nn.utils.rnn.pad_sequence(
                    [events[i] for i in ids.tolist()], batch_first=True
                ).long()
            return net(tokens[ids].long(), base[ids], actions)

        for epoch in range(1, epochs + 1):
            net.train()
            for ids in batches(~valid, True):
                logits = predict(ids)
                loss = F.cross_entropy(logits.flatten(0, 1), y[ids].flatten())
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1)
                opt.step()
            net.eval()
            with torch.no_grad():
                groups = list(batches(valid, False))
                val = torch.cat([predict(ids) for ids in groups])
                ids = torch.cat(groups)
                row = dict(epoch=epoch, **metrics(tokens[ids], y[ids], val))
            print(name, row, flush=True)
            log[name].append(row)
            if row["live"]["nll"] < best:
                best = row["live"]["nll"]
                payload = torch.load(WEB / "tactic010.pt", map_location="cpu", weights_only=True)
                payload.update(
                    intercept=True,
                    coverage=True,
                    tracks=net.state_dict(),
                    use_trace=name == "history",
                    tracks_epoch=epoch,
                )
                save(out / (name + ".pt"), payload)
                if name == "history":
                    save(out / "defended.pt", payload | {"raid": True})
    (out / "metrics.json").write_text(json.dumps(log, indent=2))
    return log


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--games", nargs="+", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--seed", type=int, default=1403, help="model initialization and minibatches")
    args = p.parse_args()
    fit(samples(args.games), args.out, args.epochs, seed=args.seed)
