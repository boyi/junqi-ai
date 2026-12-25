"""Predict original enemy ranks and a joint forward formation from private observations."""

from collections import defaultdict, deque
from hashlib import sha256
import json

import torch
from torch import nn
from torch.nn import functional as F
from junqi.envs.game import bucket, replay
from junqi.search.evidence import Evidence, ORIGINS
from junqi.training.branches import decision
from junqi.training.storage import records, save

SLOTS = ((26, 1), (28, 1), (20, 10), (22, 10), (24, 10))


def pattern(board):
    return sum(1 << k for k, (t, r) in enumerate(SLOTS) if board[t] == -r)


def inputs(e, past):
    x = []
    for i, t in enumerate(ORIGINS):
        valid = [float(r in e.options[t]) for r in range(1, 13)]
        x.append(
            valid
            + [
                e.location.get(t, 60) / 60,
                min(e.steps[t], 6) / 6,
                min(e.kills[t], 4) / 4,
                float(t in e.location),
            ]
            + past[i]
        )
    return x


class Belief(nn.Module):
    def __init__(self):
        super().__init__()
        self.pos = nn.Embedding(25, 12)
        self.local = nn.Sequential(nn.Linear(40, 48), nn.ReLU(), nn.Linear(48, 24), nn.ReLU())
        self.context = nn.Sequential(nn.Linear(25 * 24, 48), nn.ReLU())
        self.rank = nn.Linear(72, 12)
        self.shape = nn.Linear(48, 32)

    def forward(self, x):
        h = self.local(torch.cat((x, self.pos.weight.expand(len(x), -1, -1)), 2))
        c = self.context(h.flatten(1))
        logits = self.rank(torch.cat((h, c[:, None].expand(-1, 25, -1)), 2))
        return logits.masked_fill(x[:, :, :12] == 0, -torch.inf), self.shape(c)


def dataset(games, old):
    source = json.loads((old / "source.json").read_text())
    data = list(records(games))
    if len(data) != source["games"]:
        raise ValueError("game count mismatch")
    histories = defaultdict(lambda: deque(maxlen=32))
    xs, ys, shapes, folds, rows = [], [], [], [], []
    last = 0
    for row in records(old / "rows.jsonl"):
        g = row["game"]
        rec = data[g - 1]
        if g <= last or rec["game"] != g:
            raise ValueError("unordered game")
        last = g
        replay(rec)
        ply = row["ply"]
        side = rec["events"][ply][0]
        board = rec["initial"]
        real = [-x for x in board[::-1]] if side else board
        if (
            real != row["boards"][0]
            or max(bucket(real[30:]), bucket([-x for x in real[:30][::-1]])) >= 8
        ):
            raise ValueError("training layout mismatch")
        v = decision(rec, ply)
        e = Evidence(v.history)
        fold = g % 3 if g <= source["games"] * 7 // 8 else 3
        # Use only earlier public prefixes from the same opponent role and fold.
        past = histories[fold, rec["players"][1 - side]]
        avg = torch.stack(list(past)).mean(0) if past else torch.zeros(25, 12)
        x = inputs(e, avg.tolist())
        allowed = torch.tensor(x)[:, :12]
        past.append(allowed / allowed.sum(1, keepdim=True))
        xs.append(x)
        ys.append([-real[t] - 1 for t in ORIGINS])
        shapes.append(pattern(real))
        folds.append(fold)
        rows.append((row, v))
    return rows, torch.tensor(xs), torch.tensor(ys), torch.tensor(shapes), torch.tensor(folds)


def predict(x, y, labels, folds, out):
    rank = torch.zeros(len(x), 25, 12)
    shape = torch.zeros(len(x), 32)
    for k in range(4):
        torch.manual_seed(435000 + k)
        model = Belief()
        opt = torch.optim.AdamW(model.parameters(), lr=0.004)
        train = torch.where((folds != k) & (folds < 3))[0]
        for _ in range(9):
            for ids in train[torch.randperm(len(train))].split(128):
                a, b = model(x[ids])
                loss = F.cross_entropy(a.flatten(0, 1), y[ids].flatten()) + 0.25 * F.cross_entropy(
                    b, labels[ids]
                )
                if not loss.isfinite():
                    raise ValueError("invalid rank targets")
                opt.zero_grad()
                loss.backward()
                opt.step()
        with torch.no_grad():
            a, b = model(x[folds == k])
            rank[folds == k] = a.softmax(-1)
            shape[folds == k] = b.softmax(-1)
        if k == 3:
            save(out / "belief.pt", model.state_dict())
        print("fold", k, flush=True)
    return rank, shape


def prepare(base, games, old, out):
    torch.set_num_threads(1)
    source = json.loads((old / "source.json").read_text())
    if sha256(base.read_bytes()).hexdigest() != source["base"]:
        raise ValueError("wrong base")
    out.mkdir(parents=True, exist_ok=False)
    rows, x, y, labels, folds = dataset(games, old)
    rank, shape = predict(x, y, labels, folds, out)
    save(out / "predictions.pt", dict(rank=rank, shape=shape, ids=[r["game"] for r, v in rows]))
    (out / "source.json").write_text(json.dumps(source))
