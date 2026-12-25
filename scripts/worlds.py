"""Counterfactual training with matched moves across compatible hidden setups."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from random import Random

import torch
from torch import nn
from junqi.agents.baselines import threats
from junqi.envs.game import bucket, replay
from junqi.models.policy import encode
from junqi.search.evidence import Evidence, ORIGINS
from junqi.search.sampling import Sampler, opening
from junqi.search.tree import Simulation
from junqi.training.branches import decision, finish
from junqi.training.storage import records, save
from scripts.counterfactual import features
from scripts.scale_eval import read

KINDS = ("flag", "engineer", "officer", "probe")


def candidate(v, p):
    order = sorted((i for i, q in enumerate(p) if q > 0), key=p.__getitem__, reverse=True)
    if len(order) < 2:
        return
    a, b = order[:2]
    i, j = v.actions[a]
    x, y = v.actions[b]
    board = v.board
    if 10 in (board[i], board[x]) or -12 in (board[j], board[y]):
        return
    if threats(v) or j in (1, 3) or y in (1, 3):
        kind = "flag"
    elif 1 in (board[i], board[x]):
        kind = "engineer"
    elif max(board[i], board[x]) >= 8 and min(board[j], board[y]) < 0:
        kind = "officer"
    elif any(board[z] < 0 and not v.moved[z] for z in (j, y)):
        kind = "probe"
    else:
        return
    return kind, [a, b]


def vector(v, p, kind, ids):
    return features(v, p, ids)[0] + [int(kind == k) for k in KINDS] + [int(bool(threats(v)))]


def worlds(v, odds, rng):
    evidence = Evidence(v.history)
    weights = [odds[evidence.location[t]] if t in evidence.location else [1] * 12 for t in ORIGINS]
    sampler = Sampler(evidence, weights)
    own = opening(v)[30:]
    if bucket(own) >= 8:
        raise ValueError("own layout outside train")
    seen = set()
    for _ in range(24):
        enemy = sampler.draw(rng)
        half = [enemy.get(i, 0) for i in reversed(range(30))]
        if bucket(half) >= 8 or tuple(half) in seen:
            continue
        board = [-x for x in reversed(half)] + own
        try:
            sim = Simulation(board, v.history)
        except ValueError:
            continue
        if sim.game.is_terminal() or sim.decision() != v:
            continue
        seen.add(tuple(half))
        yield board


def init(base):
    global actor
    torch.set_num_threads(1)
    actor = read(base)[0]


def positions(r):
    board = r["initial"]
    if max(bucket(board[30:]), bucket([-x for x in board[:30][::-1]])) >= 8:
        raise ValueError("training games required")
    replay(r)
    rng = Random(432000 + r["game"])
    for ply in rng.sample(range(len(r["events"])), min(6, len(r["events"]))):
        v = decision(r, ply)
        real = [-x for x in board[::-1]] if r["events"][ply][0] else board
        yield r["game"], ply, v, real


@torch.no_grad()
def collect(batch):
    pos = [x for r in batch for x in positions(r)]
    data = encode([x[2] for x in pos], informed=True)
    probs = actor(data).softmax(1).tolist()
    odds = actor.ranks(data).softmax(2).tolist()
    rows, sims = [], []
    done = set()
    for (game, ply, v, real), p, dist in zip(pos, probs, odds, strict=True):
        if game in done:
            continue
        p = p[: len(v.actions)]
        pair = candidate(v, p)
        if pair is None:
            continue
        kind, ids = pair
        boards = [real]
        for board in worlds(v, dist, Random(4321000 + game)):
            if board != real:
                boards.append(board)
            if len(boards) == 3:
                break
        if len(boards) != 3:
            continue
        done.add(game)
        actions = [v.actions[i] for i in ids]
        for board in boards:
            for action in actions:
                sim = Simulation(board, v.history)
                if sim.decision() != v:
                    raise ValueError("inconsistent private view")
                sim.move(action)
                sims.append(sim)
        rows.append(
            dict(
                game=game,
                ply=ply,
                kind=kind,
                x=vector(v, p, kind, ids),
                actions=actions,
                boards=boards,
            )
        )
    values = iter(finish(actor, sims))
    for r in rows:
        r["scores"] = [[next(values), next(values)] for _ in range(3)]
    return rows


def generate(base, games, out, workers):
    data = list(records(games))
    if not data or [r["game"] for r in data] != list(range(1, len(data) + 1)):
        raise ValueError("expected consecutive games")
    out.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(workers, initializer=init, initargs=(base,)) as executor:
        batches = (data[i : i + 32] for i in range(0, len(data), 32))
        with (out / "rows.jsonl").open("w") as f:
            for rows in executor.map(collect, batches):
                for row in rows:
                    print(json.dumps(row), file=f)
    (out / "source.json").write_text(
        json.dumps(dict(games=len(data), base=sha256(base.read_bytes()).hexdigest()))
    )


def net():
    return nn.Sequential(
        nn.Linear(41, 32), nn.Tanh(), nn.Linear(32, 16), nn.Tanh(), nn.Linear(16, 1), nn.Tanh()
    )


def fit(root):
    torch.set_num_threads(1)
    source = json.loads((root / "source.json").read_text())
    rows = list(records(root / "rows.jsonl"))
    x = torch.tensor([r["x"] for r in rows], dtype=torch.float32)
    raw = torch.tensor([r["scores"] for r in rows], dtype=torch.float32)
    delta = raw[:, :, 1] - raw[:, :, 0]
    train = torch.tensor([r["game"] <= source["games"] * 7 // 8 for r in rows])
    if not train.any() or train.all():
        raise ValueError("missing training or validation positions")
    report = {}
    for mode, y in (("single", delta[:, 0]), ("multi", delta.mean(1))):
        torch.manual_seed(432101)
        model = net()
        opt = torch.optim.AdamW(model.parameters(), lr=0.003)
        ids = torch.where(train)[0]
        for _ in range(12):
            for idx in ids[torch.randperm(len(ids))].split(128):
                loss = (model(x[idx]).flatten() - y[idx]).square().mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
        save(
            root / f"{mode}.pt",
            dict(weights=model.state_dict(), base=source["base"], threshold=0.04),
        )
        pred = model(x).detach().flatten()
        report[mode] = {}
        for kind in KINDS:
            mask = torch.tensor([r["kind"] == kind for r in rows])
            chosen = mask & ~train & (pred > 0.04)
            conflict = (delta.min(1).values < 0) & (delta.max(1).values > 0)
            report[mode][kind] = dict(
                train=int((train & mask).sum()),
                valid=int((mask & ~train).sum()),
                reversed=int((mask & conflict).sum()),
                changes=int(chosen.sum()),
                gain=float(delta[chosen, 0].sum()),
            )
    (root / "fit.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("base", "games", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    generate(**vars(args))
    fit(args.out)
