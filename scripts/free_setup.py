"""Autoregressive placement with legal masks, followed by online return updates."""

import argparse
from pathlib import Path
from random import Random

import torch
from torch import nn
from torch.nn import functional as F

from junqi.envs.game import bucket, CAMPS
from junqi.models.informed import COUNTS
from junqi.training.storage import records, save

ORDER = [r for r in (12, 11, 10, 1, 9, 8, 7, 6, 5, 4, 3, 2) for _ in range(COUNTS[r])]
CELLS = [i for i in range(30) if i + 30 not in CAMPS]


def legal(rank, i):
    return (
        i in CELLS
        and (rank != 12 or i in (26, 28))
        and (rank != 11 or i >= 20)
        and (rank != 10 or i >= 5)
    )


class Setup(nn.Module):
    def __init__(self):
        super().__init__()
        self.step = nn.Embedding(25, 16)
        self.prev = nn.Embedding(31, 16)
        self.gru = nn.GRU(32, 64, batch_first=True)
        self.logits = nn.Linear(64, 30)
        self.register_buffer(
            "valid", torch.tensor([[legal(r, i) for i in range(30)] for r in ORDER])
        )

    def forward(self, moves):
        n = moves.size(0)
        prev = F.pad(moves[:, :-1], (1, 0), value=30)
        used = F.one_hot(prev, 31).cumsum(1)[:, :, :30] > 0
        x = torch.cat([self.step(torch.arange(25)).expand(n, -1, -1), self.prev(prev)], -1)
        return (self.logits(self.gru(x)[0]) + getattr(self, "preference", 0)).masked_fill(
            used | ~self.valid, -torch.inf
        )

    @torch.no_grad()
    def draw(self, n):
        prev = torch.full((n,), 30)
        used = torch.zeros(n, 30, dtype=torch.bool)
        hidden = None
        moves = []
        for k in range(25):
            x = torch.cat([self.step.weight[k].expand(n, -1), self.prev(prev)], -1)
            output, hidden = self.gru(x[:, None], hidden)
            logits = (
                self.logits(output[:, 0])
                + (self.preference[k] if hasattr(self, "preference") else 0)
            ).masked_fill(used | ~self.valid[k], -torch.inf)
            prev = torch.multinomial(logits.softmax(-1), 1).flatten()
            used[torch.arange(n), prev] = True
            moves.append(prev)
        return torch.stack(moves, 1)

    @torch.no_grad()
    def sample(self, n, split):
        if n < 1:
            raise ValueError("positive number required")
        valid = {"train": range(8), "test": [9], "dev": [8]}[split]
        selected = []
        while len(selected) < n:
            size = max(32, (n - len(selected)) * (2 if split == "train" else 11))
            moves = self.draw(size)
            boards = torch.zeros(size, 30, dtype=torch.long).scatter_(
                1, moves, torch.tensor(ORDER).expand(size, -1)
            )
            selected.extend(
                (m, b) for m, b in zip(moves.tolist(), boards.tolist()) if bucket(b) in valid
            )
        seq, halves = zip(*selected[:n])
        return torch.tensor(seq), list(halves)


def sequence(h, rng):
    tiles = {r: [] for r in ORDER}
    for i in CELLS:
        tiles[h[i]].append(i)
    for cells in tiles.values():
        rng.shuffle(cells)
    return [tiles[r].pop() for r in ORDER]


def augment(h, rng):
    h = h.copy()
    # Diversify demonstrations only. At inference the network has no pattern constraints.
    if rng.random() < 0.85:
        for rank in (1, 10):
            front = [i for i in CELLS if h[i] == rank and i < (5 if rank == 1 else 10)]
            rng.shuffle(front)
            for i in front[: rng.choice((1, 1, 2))]:
                j = rng.choice([j for j in CELLS if 10 <= j < 25 and 2 <= h[j] <= 7])
                h[i], h[j] = h[j], h[i]
    return h


def fit(files, out, seed, plain=False):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = Random(seed)
    model = Setup()
    data = []
    for path in files:
        for rec in records(path):
            for side, h in enumerate(
                [rec["initial"][30:], [-x for x in rec["initial"][:30][::-1]]]
            ):
                if bucket(h) >= 8:
                    raise ValueError("nontraining half")
                if rec["players"][side] == "current" and rec["result"][0] == side:
                    a = h if plain else augment(h, rng)
                    data.append(sequence(a if bucket(a) < 8 else h, rng))
    if not data or out.exists():
        raise ValueError("need training wins and new path")
    x = torch.tensor(data)
    opt = torch.optim.AdamW(model.parameters(), lr=0.006)
    for epoch in range(10):
        for ids in torch.randperm(len(x)).split(256):
            batch = x[ids]
            loss = F.cross_entropy(model(batch).flatten(0, 1), batch.flatten())
            opt.zero_grad()
            loss.backward()
            opt.step()
        print(epoch + 1, len(data), loss.item(), flush=True)
    save(out, model.state_dict())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("files", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=428001)
    parser.add_argument("--plain", action="store_true")
    fit(**vars(parser.parse_args()))
