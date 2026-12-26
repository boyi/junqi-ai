"""Counterfactual move choice conditioned on public rank beliefs."""

import argparse
from hashlib import sha256
import json
from math import log2

import torch
from torch import nn

from junqi.agents.inference import Player
from junqi.search.evidence import Evidence, ORIGINS, combat
from junqi.training.storage import save
from scripts.formation_belief import Belief, dataset, inputs, predict
from scripts.scale_eval import read
from scripts.world_calibrate import threshold
from scripts.world_eval import Policy
from scripts.worlds import KINDS, candidate, net, vector

EMPTY = [[0.0] * 12 for _ in ORIGINS]


def prepare(games, old, out):
    torch.set_num_threads(1)
    out.mkdir(parents=True, exist_ok=False)
    rows, x, y, labels, folds = dataset(games, old / "run")
    x[:, :, 16:] = 0
    rank, _ = predict(x, y, labels, folds, out)
    save(out / "ranks.pt", dict(rank=rank, ids=[r["game"] for r, v in rows]))


def exchange(rank, probs):
    outcomes = [0.0] * 4
    for r, p in enumerate(probs, 1):
        outcomes[combat(rank, r) - 1] += p
    entropy = -sum(p * log2(p) for p in outcomes if p > 0)
    return list(probs) + outcomes + [entropy / 2]


def enrich(v, moves, e, rank):
    extra = []
    for i, j in moves:
        if v.board[j] >= 0:
            extra.extend([0.0] * 17)
            continue
        t = e.at[j]
        if rank is None:
            opts = e.options[t]
            probs = [float(r in opts) / len(opts) for r in range(1, 13)]
        else:
            probs = rank[ORIGINS.index(t)].tolist()
        extra.extend(exchange(v.board[i], probs))
    return extra


def network():
    return nn.Sequential(
        nn.Linear(75, 32), nn.Tanh(), nn.Linear(32, 16), nn.Tanh(), nn.Linear(16, 1), nn.Tanh()
    )


def cutoff(p, k):
    if k == 0:
        return 1.0
    if k == len(p):
        return -2.0
    return threshold(p, k)


def fit(games, old, out):
    torch.set_num_threads(1)
    rows, _, _, _, folds = dataset(games, old / "run")
    pred = torch.load(out / "ranks.pt", weights_only=True, map_location="cpu")
    if pred["ids"] != [r["game"] for r, v in rows]:
        raise ValueError("mismatched rank predictions")
    data = torch.tensor([r["x"] for r, v in rows], dtype=torch.float32)
    scores = torch.tensor([r["scores"] for r, v in rows], dtype=torch.float32)
    y = (scores[:, :, 1] - scores[:, :, 0]).mean(1)
    base = torch.load(old / "calibrated/multi.pt", weights_only=True, map_location="cpu")
    original = net()
    original.load_state_dict(base["weights"])
    swap = original(data).detach().flatten() > base["threshold"]
    train = torch.where(folds < 3)[0]
    evidence = [Evidence(v.history) for _, v in rows]
    report = {}
    for mode in ("uniform", "learned"):
        extras = [
            enrich(v, r["actions"], evidence[i], pred["rank"][i] if mode == "learned" else None)
            for i, (r, v) in enumerate(rows)
        ]
        x = torch.cat((data, torch.tensor(extras, dtype=torch.float32)), 1)
        torch.manual_seed(436001)
        model = network()
        opt = torch.optim.AdamW(model.parameters(), lr=0.003)
        for _ in range(12):
            for ids in train[torch.randperm(len(train))].split(128):
                loss = (model(x[ids]).flatten() - y[ids]).square().mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
        values = model(x).detach().flatten()
        cuts = {}
        report[mode] = {}
        for k in KINDS:
            mask = (folds == 3) & torch.tensor([r["kind"] == k for r, v in rows])
            count = int(swap[mask].sum())
            cuts[k] = cutoff(values[mask], count)
            selected = mask & (values > cuts[k])
            report[mode][k] = dict(
                count=count,
                cut=cuts[k],
                gain=float((scores[selected, 0, 1] - scores[selected, 0, 0]).sum()),
            )
        save(
            out / f"{mode}.pt",
            dict(
                weights=model.state_dict(),
                cuts=cuts,
                base=base["base"],
                belief=sha256((out / "belief.pt").read_bytes()).hexdigest(),
            ),
        )
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(report)


class Live(Policy):
    def __init__(self, base, bomb, previous, root, mode):
        super().__init__(base, bomb, previous)
        state = torch.load(root / f"{mode}.pt", map_location="cpu", weights_only=True)
        if state["base"] != sha256(base.read_bytes()).hexdigest():
            raise ValueError("base mismatch")
        self.delta = network()
        self.delta.load_state_dict(state["weights"])
        self.cuts = state["cuts"]
        self.belief = None
        if mode == "learned":
            path = root / "belief.pt"
            if sha256(path.read_bytes()).hexdigest() != state["belief"]:
                raise ValueError("belief mismatch")
            self.belief = Belief()
            self.belief.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))

    @torch.no_grad()
    def refine(self, actor, v, prior):
        pair = candidate(v, prior)
        if pair is None:
            return super().refine(actor, v, prior)
        kind, ids = pair
        moves = [v.actions[i] for i in ids]
        extra = [0.0] * 34
        if any(v.board[j] < 0 for _, j in moves):
            e = Evidence(v.history)
            rank = None
            if self.belief is not None:
                x = torch.tensor([inputs(e, EMPTY)], dtype=torch.float32)
                rank = self.belief(x)[0][0].softmax(1)
            extra = enrich(v, moves, e, rank)
        row = vector(v, prior, kind, ids) + extra
        if self.delta(torch.tensor(row, dtype=torch.float32)).item() > self.cuts[kind]:
            return [float(i == ids[1]) for i in range(len(prior))]
        return prior


class LivePlayer(Player):
    """Use the tested policy with the existing own-setup and public-events API."""

    def __init__(self, base, bomb, previous, root):
        self.actor = read(base)[0]
        self.actor.search = Live(base, bomb, previous, root, "learned")
        self.actor.eval()


if __name__ == "__main__":
    from pathlib import Path

    p = argparse.ArgumentParser()
    for name in ("games", "old", "out"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    prepare(**vars(args))
    fit(**vars(args))
