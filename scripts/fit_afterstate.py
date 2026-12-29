"""Learn a symmetric score correction from games and matched one-move alternatives."""

import argparse
import json
from copy import deepcopy
from pathlib import Path
from random import Random

import torch
from junqi._engine import Game
from torch.nn.functional import binary_cross_entropy_with_logits

from junqi.envs.game import bucket, replay, rotate
from junqi.models.afterstate import Afterstate, encode, inputs
from junqi.models.policy import load_actor
from junqi.search.tree import Simulation
from junqi.training.branches import decision
from junqi.training.storage import records, save


def canonical(board):
    a = tuple(board)
    b = tuple(-x for x in board[::-1])
    return min(
        a,
        b,
        *(
            tuple(y for i in range(0, 60, 5) for y in x[i : i + 5][::-1])
            for x in (a, b)
        ),
    )


def checked(item, valid, seen):
    r = item["game"]
    b = r["initial"]
    allowed = [8] if valid else range(8)
    if not all(bucket(h) in allowed for h in (b[30:], [-x for x in b[:30][::-1]])):
        raise ValueError("wrong layout split")
    key = canonical(b)
    if key in seen:
        raise ValueError("duplicate layout")
    seen.add(key)
    replay(r)
    return r


def examples(item, r, raw, labels, pairs, rng):
    def observe(game, hist, score):
        labels.append(score)
        raw.append(encode(*game.get_global_state(), hist))
        return len(raw) - 1

    events = r["events"]
    if item["name"] != "mixed":
        # Quick-play records provide prefixes only. Train on full-search outcomes.
        game = Game(r["initial"], r["first"])
        winner = r["result"][0]
        picked = set(rng.sample(range(len(events)), min(18, len(events))))
        for t, e in enumerate(events):
            if t in picked:
                observe(game, events[:t], 0.5 if winner == 2 else float(winner == 0))
            game.step(tuple(e[1:3]))
    if "lines" not in item:
        return
    if len(item["lines"]) != 2 or len(set(map(tuple, item["ms"]))) != 2:
        raise ValueError("need two different moves")
    t = item["t"]
    v = decision(r, t)
    b = r["initial"]
    if events[t][0]:
        b = [-a for a in b[::-1]]
    roots = []
    for m, line in zip(item["ms"], item["lines"], strict=True):
        s = Simulation(b, v.history)
        if (
            s.decision() != v
            or tuple(m) not in v.actions
            or list(m) != line["events"][0][1:3]
        ):
            raise ValueError("bad paired root")
        length = len(line["events"])
        picked = set(rng.sample(range(1, length), min(10, length - 1)))
        for k, e in enumerate(line["events"], 1):
            s.move(rotate(e[1:3], e[0]))
            if s.prefix[-1] != tuple(e):
                raise ValueError("bad paired continuation")
            if k < length and (k == 1 or k in picked):
                index = observe(s.game, s.history, line["score"])
                if k == 1:
                    roots.append(index)
        if (
            not s.game.is_terminal()
            or (1 + s.game.get_rewards()[0]) / 2 != line["score"]
        ):
            raise ValueError("wrong outcome")
    if len(roots) == 2:
        pairs.append(roots)


def dataset(paths, search, valid, seen):
    raw, labels, pairs = [], [], []
    rng = Random(75551 + valid)
    for path in paths:
        for item in records(path / ("valid.jsonl" if valid else "train.jsonl")):
            r = checked(item, valid, seen)
            examples(item, r, raw, labels, pairs, rng)
    if not pairs:
        raise ValueError("no live comparisons")
    x = torch.cat(
        [inputs(search, b) for b in torch.tensor(raw, dtype=torch.float32).split(2048)]
    )
    return x, torch.tensor(labels, dtype=torch.float32), torch.tensor(pairs)


def metrics(logit, y, pairs):
    error = logit.sigmoid() - y
    diff = error[pairs].diff(dim=1).flatten()
    return [float(error.square().mean()), float(diff.square().mean())]


def fit(train, valid, seed=75041, epochs=30, paired=True):
    torch.manual_seed(seed)
    net = Afterstate()
    x, y, pairs = train
    net.mean.copy_(x.mean((0, 1)))
    net.scale.copy_(x.std((0, 1), unbiased=False).clamp_min(0.25))
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.03)
    u, z, indices = valid
    base = metrics(u[:, 0, -1], z, indices)
    best, chosen, at, score = deepcopy(net.state_dict()), base, 0, 2.0
    for epoch in range(1, epochs + 1):
        for rows in torch.randperm(len(x)).split(512):
            logit = net(x[rows])
            loss = binary_cross_entropy_with_logits(logit, y[rows])
            if paired:
                subset = pairs[torch.randint(len(pairs), (48,))]
                pred = net(x[subset.flatten()]).sigmoid().view(-1, 2)
                delta = (pred - y[subset]).diff(dim=1)
                loss = loss + 0.35 * delta.square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            now = metrics(net(u), z, indices)
            objective = sum(s / max(t, 1e-8) for s, t in zip(now, base, strict=True))
            if objective < score:
                best, chosen, at, score = (
                    deepcopy(net.state_dict()),
                    now,
                    epoch,
                    objective,
                )
    return best, {"base": base, "selected": chosen, "epoch": at, "paired": paired}


def run(base, paths, out):
    torch.set_num_threads(1)
    search = load_actor(base).search
    if search.engagement is None or search.afterstate is not None:
        raise ValueError("expected 061")
    out.mkdir(parents=True, exist_ok=False)
    seen = set()
    data = [dataset(paths, search, valid, seen) for valid in (False, True)]
    print(
        json.dumps(
            {
                "layouts": len(seen),
                "sizes": [[len(x), len(pairs)] for x, _, pairs in data],
            }
        ),
        flush=True,
    )
    winner = None
    for paired in (False, True):
        state, report = fit(*data, paired=paired)
        save(out / ("paired.pt" if paired else "single.pt"), state)
        print(json.dumps(report), flush=True)
        cost = sum(
            a / max(b, 1e-8)
            for a, b in zip(report["selected"], report["base"], strict=True)
        )
        if winner is None or cost < winner[0]:
            winner = (cost, paired, state)
    save(out / "best.pt", winner[2])
    print(json.dumps({"selected_pair_loss": winner[1]}), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("paths", type=Path, nargs="+")
    args = p.parse_args()
    run(args.base, args.paths, args.out)
