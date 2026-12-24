"""Continue 026 with a wider formation distribution and frozen opponents."""

import argparse
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from random import Random

import torch

from junqi._engine import formation
from junqi.envs.game import arrange, bucket
from junqi.models.policy import Critic, load_actor
from junqi.training.games import Table, play
from junqi.training.storage import append, save, version
from scripts.joint_play import BASE, Joint, Opening, candidates, result, update


def half(rng, split, style, flag=None):
    if flag not in (None, 26, 28) or style not in (
        "screen",
        "free",
        "mine",
        "bomb",
        "advanced",
        "center",
        "flank",
    ):
        raise ValueError("bad flag position or style")
    allowed = {"train": range(8), "dev": [8], "test": [9]}[split]
    while True:
        h = formation(rng.getrandbits(64), 0)[30:]
        if flag is not None and h.index(12) != flag:
            continue
        arrange(h, style if style in ("advanced", "center", "flank") else "screen", rng)
        if style in ("mine", "free"):
            for _ in range(1 if style == "mine" else rng.randint(1, 3)):
                a = rng.choice([i for i, r in enumerate(h) if r == 11])
                b = rng.choice([i for i in range(20, 30) if 0 < h[i] < 11])
                h[a], h[b] = h[b], h[a]
        if style in ("bomb", "free"):
            a = rng.choice([i for i, r in enumerate(h) if r == 10])
            b = rng.choice([i for i in range(5, 30) if 0 < h[i] < 10])
            h[a], h[b] = h[b], h[a]
        if style == "free":
            a, b = rng.sample([i for i, r in enumerate(h) if 0 < r < 10 and i < 25], 2)
            h[a], h[b] = h[b], h[a]
        if bucket(h) in allowed:
            return h


def pool(rng, split):
    return [
        half(rng, split, style, flag)
        for style in ("screen", "mine", "bomb", "free")
        for flag in (26, 28)
    ] + [half(rng, split, rng.choice(("advanced", "center", "flank")))]


def lineup(step, i):
    role = "current" if i < 20 else ("base", "old", "snapshot")[(i - 20) // 4]
    return ("current", role) if (i + step) % 2 else (role, "current")


def train(initial, out, seed, steps, resume=None):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = Random(seed)
    digest = sha256(initial.read_bytes()).hexdigest()
    start = torch.load(initial, weights_only=True, map_location="cpu")
    actor, critic, opening = Joint(), Critic(), Opening()
    actor.load_state_dict(start["actor"])
    opening.load_state_dict(start["opening"])
    old, fixed = deepcopy(actor), deepcopy(opening)
    base = load_actor(BASE)
    rank = list(actor.rank_head.parameters()) + list(actor.location.parameters())
    opt = torch.optim.Adam(
        [
            dict(params=rank, lr=0.0015),
            dict(
                params=[p for p in actor.parameters() if all(p is not q for q in rank)], lr=0.00007
            ),
            dict(params=critic.parameters(), lr=0.001),
        ]
    )
    layout_opt = torch.optim.Adam(opening.parameters(), lr=0.002)
    first = count = 0
    snapshot, snapshot_open = deepcopy(actor), deepcopy(opening)
    if resume:
        ck = torch.load(resume, map_location="cpu", weights_only=True)
        if (ck["initial"], ck["seed"], ck["code"]) != (digest, seed, version()):
            raise ValueError("incompatible checkpoint")
        first, count = ck["step"], ck["decisions"]
        for name, model in [
            ("actor", actor),
            ("critic", critic),
            ("opening", opening),
            ("opt", opt),
            ("layout_opt", layout_opt),
            ("snapshot", snapshot),
            ("snapshot_open", snapshot_open),
        ]:
            model.load_state_dict(ck[name])
        rng.setstate(ck["rng"])
        torch.set_rng_state(ck["torch_rng"])
    if steps <= first:
        raise ValueError("increase absolute steps")
    out.mkdir(parents=True, exist_ok=False)
    for step in range(first + 1, steps + 1):
        if (step - 1) % 32 == 0:
            snapshot, snapshot_open = deepcopy(actor), deepcopy(opening)
        players = [lineup(step, i) for i in range(32)]
        roles = [r for pair in players for r in pair]
        pools = torch.tensor([pool(rng, "train") for _ in roles])
        dist = torch.distributions.Categorical(logits=opening(pools))
        picks = dist.sample()
        mask = torch.tensor([r == "current" for r in roles])
        # Frozen players never contribute to either gradient. 026 uses its
        # original eight candidates, while snapshots use the expanded pool.
        with torch.no_grad():
            old_seats = [i for i, r in enumerate(roles) if r == "old"]
            old_pools = torch.tensor([candidates(rng, "train") for _ in old_seats])
            old_picks = torch.distributions.Categorical(logits=fixed(old_pools)).sample()
            past_seats = [i for i, r in enumerate(roles) if r == "snapshot"]
            past_logits = snapshot_open(pools[past_seats])
            picks[past_seats] = torch.distributions.Categorical(logits=past_logits).sample()
        halves = pools[torch.arange(len(roles)), picks]
        halves[old_seats] = old_pools[torch.arange(len(old_seats)), old_picks]
        halves = halves.tolist()
        for i, r in enumerate(roles):
            if r == "base":
                halves[i] = half(rng, "train", "screen")
        tables = [
            Table(
                (step - 1) * 32 + i + 1,
                [-x for x in halves[2 * i + 1][::-1]] + halves[2 * i],
                (i // 2) % 2,
                names,
            )
            for i, names in enumerate(players)
        ]
        models = dict(current=actor, base=base, old=old, snapshot=snapshot)
        play(tables, models, rng, critic=critic, sample=True)
        rewards = torch.tensor([result(t, s) for t in tables for s in (0, 1)])
        objective = dist.log_prob(picks) * rewards + 0.10 * dist.entropy()
        layout_opt.zero_grad()
        (-objective[mask].mean()).backward()
        layout_opt.step()
        n, loss = update(actor, critic, opt, tables)
        count += n
        append(out / "games.jsonl", [t.record() for t in tables])
        row = dict(
            step=step,
            decisions=count,
            loss=loss,
            entropy=dist.entropy()[mask].mean().item(),
            picks=picks[mask].bincount(minlength=9).tolist(),
        )
        append(out / "progress.jsonl", [row])
        if step % 32 == 0 or step == steps:
            save(
                out / f"{step}.pt",
                dict(
                    actor=actor.state_dict(),
                    opening=opening.state_dict(),
                    critic=critic.state_dict(),
                    opt=opt.state_dict(),
                    layout_opt=layout_opt.state_dict(),
                    snapshot=snapshot.state_dict(),
                    snapshot_open=snapshot_open.state_dict(),
                    seed=seed,
                    step=step,
                    decisions=count,
                    initial=digest,
                    code=version(),
                    rng=rng.getstate(),
                    torch_rng=torch.get_rng_state(),
                ),
            )
            print(row, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("initial", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=427101)
    parser.add_argument("--steps", type=int, default=256)
    parser.add_argument("--resume", type=Path)
    train(**vars(parser.parse_args()))
