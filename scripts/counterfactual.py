"""Learn relative returns for alternatives to a greedy bomb attack."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import torch
from torch import nn

from junqi._engine import Game
from junqi.envs.game import bucket, replay
from junqi.models.belief import possibilities
from junqi.models.policy import encode
from junqi.search.tree import Simulation
from junqi.training.branches import decision, finish
from junqi.training.storage import records, save
from scripts.scale_eval import read


def alternatives(v, probs):
    first = max(range(len(probs)), key=probs.__getitem__)
    src, dst = v.actions[first]
    if v.board[src] != 10 or v.board[dst] >= 0:
        return []
    choices = [first]
    for same in (True, False):
        group = [
            k
            for k, (i, j) in enumerate(v.actions)
            if probs[k] > 0 and v.board[i] != 10 and (j == dst) == same
        ]
        if group:
            choices.append(max(group, key=probs.__getitem__))
    return choices if len(choices) > 1 else []


def features(v, probs, choices):
    ranks = possibilities(v.history)
    dst = v.actions[choices[0]][1]
    out = []
    for k in choices:
        i, j = v.actions[k]
        options = ranks.get(j, ())
        out.append(
            [
                probs[k],
                v.board[i] / 10,
                i // 5 / 11,
                j // 5 / 11,
                j == dst,
                v.board[j] < 0,
                v.moved[j],
                v.quiet / 70,
                min(options, default=0) / 12,
                max(options, default=0) / 12,
                len(options) / 12,
                10 in options,
                11 in options,
                12 in options,
                bool(options) and max(options) < v.board[i] < 10,
                min(len(v.history), 80) / 80,
                v.board.count(10) / 2,
                v.board.count(1) / 3,
            ]
        )
    return [out[0] + other for other in out[1:]]


def prefixes(r):
    board = r["initial"]
    if max(bucket(board[30:]), bucket([-x for x in board[:30][::-1]])) >= 8:
        raise ValueError("both layouts must be training layouts")
    replay(r)
    game = Game(board, r["first"])
    for ply, (side, i, j, outcome, *_) in enumerate(r["events"]):
        if outcome and abs(game.get_global_state()[0][i]) == 10:
            v = decision(r, ply)
            initial = [-x for x in board[::-1]] if side else board
            yield r["game"], ply, v, initial
        game.step((i, j))


def init(base):
    global actor
    torch.set_num_threads(1)
    actor = read(base)[0]


@torch.no_grad()
def collect(batch):
    positions = [p for record in batch for p in prefixes(record)]
    if not positions:
        return []
    priors = actor(encode([p[2] for p in positions], informed=True)).softmax(1)
    rows, sims = [], []
    for (game, ply, v, initial), prior in zip(positions, priors, strict=True):
        p = prior[: len(v.actions)].tolist()
        ids = alternatives(v, p)
        if not ids:
            continue
        moves = [v.actions[k] for k in ids]
        rows.append(dict(game=game, ply=ply, moves=moves, x=features(v, p, ids)))
        for move in moves:
            sim = Simulation(initial, v.history)
            sim.move(move)
            sims.append(sim)
    scores = iter(finish(actor, sims))
    for row in rows:
        row["scores"] = [next(scores) for _ in row["moves"]]
    return rows


def generate(base, games, output, workers):
    data = list(records(games))
    if not data or [r["game"] for r in data] != list(range(1, len(data) + 1)):
        raise ValueError("expected consecutive game IDs")
    output.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(workers, initializer=init, initargs=(base,)) as pool:
        batches = (data[i : i + 48] for i in range(0, len(data), 48))
        with (output / "branches.jsonl").open("w") as f:
            for rows in pool.map(collect, batches):
                for row in rows:
                    print(json.dumps(row), file=f)
    (output / "source.json").write_text(
        json.dumps(dict(base=sha256(base.read_bytes()).hexdigest(), games=len(data)))
    )


def network():
    return nn.Sequential(
        nn.Linear(36, 48), nn.Tanh(), nn.Linear(48, 24), nn.Tanh(), nn.Linear(24, 1), nn.Tanh()
    )


def targets(row):
    return [x - row["scores"][0] for x in row["scores"][1:]]


def fit(root):
    torch.set_num_threads(1)
    torch.manual_seed(431001)
    source = json.loads((root / "source.json").read_text())
    split = source["games"] * 7 // 8
    rows = list(records(root / "branches.jsonl"))
    train = [r for r in rows if r["game"] <= split]
    valid = [r for r in rows if r["game"] > split]
    if not train or not valid:
        raise ValueError("need train and validation games")
    x = torch.tensor([f for r in train for f in r["x"]], dtype=torch.float32)
    y = torch.tensor([v for r in train for v in targets(r)], dtype=torch.float32)
    model = network()
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    for _ in range(16):
        for ids in torch.randperm(len(x)).split(128):
            loss = (model(x[ids]).flatten() - y[ids]).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        vx = torch.tensor([f for r in valid for f in r["x"]], dtype=torch.float32)
        pred = model(vx).flatten()
        actual = torch.tensor([v for r in valid for v in targets(r)])
        groups = pred.split([len(r["x"]) for r in valid])
        changed = [
            targets(r)[int(g.argmax())]
            for r, g in zip(valid, groups, strict=True)
            if g.max() > 0.05
        ]
    info = dict(
        train=len(train),
        valid=len(valid),
        split=split,
        predictions=len(x),
        mse=float((pred - actual).square().mean()),
        zero=float(actual.square().mean()),
        changes=len(changed),
        gain=sum(changed),
        branches=sum(len(r["scores"]) for r in rows),
    )
    save(root / "delta.pt", dict(weights=model.state_dict(), base=source["base"], threshold=0.05))
    (root / "fit.json").write_text(json.dumps(info))
    print(info)


class Intervention:
    def __init__(self, base, path):
        state = torch.load(path, weights_only=True, map_location="cpu")
        if sha256(base.read_bytes()).hexdigest() != state["base"]:
            raise ValueError("wrong frozen policy")
        self.head = network()
        self.head.load_state_dict(state["weights"])
        self.threshold = state["threshold"]

    @torch.no_grad()
    def refine(self, actor, v, prior):
        ids = alternatives(v, prior)
        if ids:
            x = torch.tensor(features(v, prior, ids), dtype=torch.float32)
            delta, idx = self.head(x).flatten().max(0)
            if delta > self.threshold:
                return [float(k == ids[1 + int(idx)]) for k in range(len(prior))]
        return prior


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("base", "games", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    generate(**vars(args))
    fit(args.output)
