"""Learn from online matches against a frozen player with cross-game memory."""

import argparse
from copy import deepcopy
from pathlib import Path
from random import Random
import torch
from junqi.training.games import Table, play
from junqi.training.storage import append, save
from scripts.free_setup import Setup
from scripts.joint_play import result
from scripts.scale_eval import read
from scripts.scale_play import pool
from scripts.layout_memory import Remember
from scripts.eval_joint_play import select


def train(base, initial, out, steps=64, seed=428002):
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    rng = Random(seed)
    out.mkdir(parents=True, exist_ok=False)
    actor, old, _ = read(base)
    setup = Setup()
    setup.load_state_dict(torch.load(initial, weights_only=True))
    anchor = deepcopy(setup).requires_grad_(False)
    opt = torch.optim.AdamW(setup.parameters(), lr=0.0007)
    history = setup.sample(100, "train")[1]
    for step in range(1, steps + 1):
        opponent = deepcopy(actor)
        opponent.search = Remember(history[-100:])
        seq, ours = setup.sample(32, "train")
        theirs = select([pool(rng, "train") for _ in ours], old, [rng.random() for _ in ours])
        games = []
        for i, (a, b) in enumerate(zip(ours, theirs, strict=True)):
            games.append(
                Table(
                    (step - 1) * 32 + i + 1,
                    [-x for x in b[::-1]] + a,
                    i % 2,
                    ("us", "memory" if i % 4 < 2 else "fixed"),
                )
            )
        play(games, dict(us=actor, memory=opponent, fixed=actor), rng)
        history.extend(ours)
        rewards = torch.tensor([result(t, 0) for t in games]).float()
        policy = torch.distributions.Categorical(logits=setup(seq))
        ref = torch.distributions.Categorical(logits=anchor(seq))
        kl = (
            policy.probs
            * (
                policy.logits.masked_fill(~torch.isfinite(policy.logits), 0)
                - ref.logits.masked_fill(~torch.isfinite(ref.logits), 0)
            )
        ).sum((1, 2))
        loss = -(policy.log_prob(seq).sum(1) * (rewards - rewards.mean())).mean() + 0.15 * kl.mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(setup.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        append(out / "games.jsonl", [t.record() for t in games])
        if step % 16 == 0 or step == steps:
            print(step, rewards.mean().item(), kl.mean().item(), flush=True)
            save(out / f"{step}.pt", setup.state_dict())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("base", "initial", "out"):
        parser.add_argument(name, type=Path)
    train(**vars(parser.parse_args()))
