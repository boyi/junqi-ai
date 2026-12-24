"""Train formation selection, masked rank prediction and play on shared games."""

import argparse
from pathlib import Path
from random import Random

import torch
from torch import nn
from torch.nn import functional as F

from junqi._engine import Game
from junqi.envs.game import bucket
from junqi.models.informed import exchange
from junqi.models.policy import Actor, Critic, encode, load_actor
from junqi.training.games import Table, play
from junqi.training.storage import append, save, version
from scripts.layout_league import sample_half

BASE = "junqi/web/informed.pt"


def variation(rng, split):
    # Move one mobile piece or bomb, preserving the flag and its mine guard.
    while True:
        half = sample_half(rng, split, ("screen",))
        i, j = rng.sample([k for k, r in enumerate(half[:25]) if 1 <= r <= 10], 2)
        if half[i] == half[j]:
            continue
        half[i], half[j] = half[j], half[i]
        if 10 not in half[:5] and bucket(half) in {"train": range(8), "test": [9]}[split]:
            return half


def candidates(rng, split):
    return [
        sample_half(rng, split, (name,))
        for name in ("screen", "screen", "flank", "center", "advanced", "fortress")
    ] + [variation(rng, split), variation(rng, split)]


class Opening(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(390, 64), nn.Tanh(), nn.Linear(64, 1))

    def forward(self, halves):
        x = F.one_hot(halves, 13).flatten(-2).float()
        return self.net(x).squeeze(-1).clamp(-5, 5)


class Joint(Actor):
    def __init__(self):
        super().__init__(informed=True)
        self.load_state_dict(load_actor(BASE).state_dict())
        self.rank_head = nn.Sequential(nn.Linear(48, 64), nn.Tanh(), nn.Linear(64, 720))
        self.location = nn.Embedding(120, 12)
        nn.init.zeros_(self.location.weight)
        self.use_ranks = True
        values = [[sum(exchange(a, (b,))) for b in range(1, 13)] for a in range(15)]
        self.register_buffer("combat", torch.tensor(values))

    def ranks(self, data):
        context, _ = self.encoder(data)
        pos = torch.arange(60) + data.state[:, 60:120] * 60
        return self.rank_head(context.detach()).view(-1, 60, 12) + self.location(pos)

    def forward(self, data):
        logits = super().forward(data)
        if not self.use_ranks:
            return logits
        src, dst = data.actions.unbind(-1)
        ids = torch.arange(len(src))[:, None]
        # Correct only the exchange estimate for attacks on still hidden targets.
        odds = self.ranks(data).detach().softmax(-1)[ids, dst]
        expectation = (odds * self.combat[data.state[ids, src]]).sum(-1)
        correction = expectation - data.tactics[..., -5:-3].sum(-1)
        return logits + 0.6 * correction * (data.state[ids, dst] == 13)


def labels(table):
    """Offline labels only. Recreate the referee after the game has finished."""
    if table.result is None:
        raise ValueError("unfinished")
    game = Game(table.initial, table.first)
    for event in table.events:
        side = event[0]
        board = game.get_global_state()[0]
        if side:
            board = [-x for x in reversed(board)]
        yield [(-x - 1) if x < 0 else -100 for x in board]
        game.step(tuple(event[1:3]))


def result(table, side):
    winner = table.result[0]
    return 0 if winner == 2 else (1 if winner == side else -1)


def update(actor, critic, optimizer, tables):
    rows = []
    for t in tables:
        truth = list(labels(t))
        for side, trace in enumerate(t.traces):
            rows.extend((d, truth[d.ply], result(t, side)) for d in trace)
    order = torch.randperm(len(rows))
    losses = []
    for batch in order.split(256):
        moves, y, returns = zip(*(rows[i] for i in batch.tolist()))
        x = encode([d.view for d in moves], informed=True)
        actions = torch.tensor([d.index for d in moves])
        old = torch.tensor([d.logp for d in moves])
        target = torch.tensor(returns).float()
        value = critic(x)
        advantage = target - torch.tensor([d.value for d in moves])
        policy = torch.distributions.Categorical(logits=actor(x))
        ratio = (policy.log_prob(actions) - old).exp()
        clipped = torch.minimum(ratio * advantage, ratio.clamp(0.8, 1.2) * advantage)
        hidden = x.state[:, :60] == 13
        rank_loss = (
            F.cross_entropy(actor.ranks(x)[hidden], torch.tensor(y)[hidden]) if hidden.any() else 0
        )
        loss = -clipped.mean() - 0.01 * policy.entropy().mean()
        loss = loss + 0.5 * F.mse_loss(value, target) + rank_loss
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(actor.parameters(), 1, error_if_nonfinite=True)
        optimizer.step()
        losses.append(float(loss.detach()))
    return len(rows), sum(losses) / len(losses)


def train(out, steps, seed):
    if steps < 1:
        raise ValueError("positive steps required")
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    rng = Random(seed)
    torch.manual_seed(seed)
    actor, critic, opening = Joint(), Critic(), Opening()
    rank = list(actor.rank_head.parameters()) + list(actor.location.parameters())
    optim = torch.optim.Adam(
        [
            dict(params=rank, lr=0.004),
            dict(
                params=[p for p in actor.parameters() if all(p is not q for q in rank)], lr=0.00012
            ),
            dict(params=critic.parameters(), lr=0.001),
        ]
    )
    layout_opt = torch.optim.Adam(opening.parameters(), lr=0.006)
    count = 0
    for step in range(1, steps + 1):
        pools = torch.tensor([candidates(rng, "train") for _ in range(64)])
        dist = torch.distributions.Categorical(logits=opening(pools))
        picks = dist.sample()
        halves = pools[torch.arange(len(picks)), picks].tolist()
        tables = []
        for i in range(32):
            board = [-x for x in halves[2 * i + 1][::-1]] + halves[2 * i]
            tables.append(Table((step - 1) * 32 + i + 1, board, i % 2, ("current", "current")))
        play(tables, {"current": actor}, rng, critic=critic, sample=True)
        rewards = torch.tensor([result(t, s) for t in tables for s in (0, 1)])
        objective = dist.log_prob(picks) * rewards + 0.07 * dist.entropy()
        layout_opt.zero_grad()
        (-objective.mean()).backward()
        layout_opt.step()
        n, loss = update(actor, critic, optim, tables)
        count += n
        append(out / "games.jsonl", [t.record() for t in tables])
        row = dict(
            step=step,
            decisions=count,
            loss=loss,
            entropy=float(dist.entropy().mean().detach()),
            mean=dist.probs.detach().mean(0).tolist(),
        )
        append(out / "progress.jsonl", [row])
        if step % 16 == 0 or step == steps:
            print(row, flush=True)
            save(
                out / f"{step}.pt",
                dict(
                    actor=actor.state_dict(),
                    opening=opening.state_dict(),
                    step=step,
                    seed=seed,
                    code=version(),
                ),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=96)
    parser.add_argument("--seed", type=int, default=426100)
    train(**vars(parser.parse_args()))
