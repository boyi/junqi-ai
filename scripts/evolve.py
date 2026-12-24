"""Matched multi-start policy gradient and MAP-Elites on complete Junqi games."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import mean
from time import monotonic

import torch
from torch import nn
from junqi.models.policy import Critic
from junqi.training.games import Table, play
from junqi.training.storage import save
from scripts.strategy import archive_step, explore
from scripts.free_setup import Setup
from scripts.joint_play import Joint, result, update
from scripts.scale_eval import read
from scripts.scale_play import pool
from scripts.eval_joint_play import select
from scripts.layout_memory import Remember

SIZE = 16
ARMS = ("rl", "evo")


class Layout(Setup):
    def __init__(self):
        super().__init__()
        self.preference = nn.Parameter(torch.zeros(25, 30))


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def unpack(state):
    actor, layout, critic = Joint(), Layout(), Critic()
    for key, network in zip(("actor", "layout", "critic"), (actor, layout, critic)):
        network.load_state_dict(state[key])
    return actor, layout, critic


def pack(actor, layout, critic):
    return dict(actor=actor.state_dict(), layout=layout.state_dict(), critic=critic.state_dict())


def style(layout, eng, bomb):
    with torch.no_grad():
        layout.preference[6:9, :5] += eng
        layout.preference[4:6, 5:10] += bomb


def initialize(base, initial, out):
    _, _, ck = read(base)
    for i in range(SIZE):
        layout = Layout()
        layout.load_state_dict(load(initial), strict=False)
        bias = (-2.4, -1.1, 0.0, 1.1)
        style(layout, bias[i // 4], bias[i % 4])
        save(
            out / f"init{i}.pt",
            dict(actor=ck["actor"], critic=ck["critic"], layout=layout.state_dict()),
        )


def cell(halves):
    engineers = mean(h[:5].count(1) for h in halves)
    bombs = mean(h[5:10].count(10) for h in halves)
    return (sum(engineers >= t for t in (0.8, 1.2, 1.6)), sum(bombs >= t for t in (0.6, 1.0, 1.4)))


def breed(parent, donor, seed):
    rng = Random(seed)
    child = deepcopy(parent)
    p = child["layout"]["preference"]
    for start, end in ((0, 1), (1, 4), (4, 6), (6, 9), (9, 25)):
        if rng.random() < 0.35:
            p[start:end] = donor["layout"]["preference"][start:end]
    gen = torch.Generator().manual_seed(seed)
    p += 0.12 * torch.randn(p.shape, generator=gen)
    p[6:9, :5] += rng.uniform(-1.4, 1.4)
    p[4:6, 5:10] += rng.uniform(-1.4, 1.4)
    p.clamp_(-5, 5)
    prior = child["actor"]["prior"]
    prior += 0.075 * torch.randn(prior.shape, generator=gen)
    return child


def boards(ours, theirs, players):
    tables = []
    for i, (a, b) in enumerate(zip(ours, theirs, strict=True)):
        side = i % 2
        red, black = (b, a) if side else (a, b)
        tables.append(
            Table(
                i + 1,
                [-x for x in black[::-1]] + red,
                (i // 2) % 2,
                players[::-1] if side else players,
            )
        )
    return tables


def validate(actor, layout, base, opening, seed):
    rng = Random(seed)
    torch.manual_seed(seed)
    with torch.no_grad():
        halves = layout.sample(256, "dev")[1]
        opponents = select(
            [pool(rng, "dev") for _ in range(32)], opening, [rng.random() for _ in range(32)]
        )
        tables = boards(halves[:32], opponents, ("new", "base"))
        play(tables, dict(new=actor, base=base), rng)
    return cell(halves), mean((result(t, i % 2) + 1) / 2 for i, t in enumerate(tables))


def worker(job, strategy=False):
    root, base_path, arm, generation, index, seed, batches, parent, donor, peer, history = job
    dest = root / arm / f"g{generation:02}-{index:02}.pt"
    if dest.exists():
        stored = load(dest)["stats"]
        expected = dict(
            arm=arm,
            generation=generation,
            index=index,
            parent=parent,
            donor=donor,
            peer=peer,
            history=history,
            games=64 * batches,
        )
        if any(stored.get(k) != v for k, v in expected.items()):
            raise ValueError("checkpoint does not match requested lineage")
        log = dest.with_suffix(".jsonl")
        if not log.exists() or len(log.read_bytes().splitlines()) != stored["games"]:
            raise ValueError("incomplete replay log for saved checkpoint")
        return stored
    torch.set_num_threads(1)
    start = monotonic()
    key = seed + 100 * generation + index
    rng = Random(key)
    torch.manual_seed(key)

    def state(path):
        return load(root / path)["state"] if not path.startswith("init") else load(root / path)

    data = state(parent)
    if donor:
        data = (explore if strategy else breed)(data, state(donor), key)
    actor, layout, critic = unpack(data)
    base, opening, _ = read(base_path)
    peer_actor, peer_setup, _ = unpack(state(peer))
    past, past_setup, _ = unpack(state(history))
    memory = deepcopy(base)
    actors = dict(current=actor, base=base, peer=peer_actor, past=past, memory=memory)
    rank = list(actor.rank_head.parameters()) + list(actor.location.parameters())
    opt = torch.optim.Adam(
        [
            dict(params=rank, lr=0.0008),
            dict(
                params=[p for p in actor.parameters() if all(p is not r for r in rank)], lr=0.00006
            ),
            dict(params=critic.parameters(), lr=0.0006),
        ]
    )
    setup_opt = torch.optim.Adam(layout.parameters(), lr=0.00065)
    count = 0
    scores = Counter()
    history_boards = layout.sample(100, "train")[1]
    games = []
    for batch in range(batches):
        role = ("base", "peer", "past", "memory")[batch % 4]
        if role == "memory":
            memory.search = Remember(history_boards[-100:])
        seq, ours = layout.sample(64, "train")
        with torch.no_grad():
            if role in ("base", "memory"):
                theirs = select(
                    [pool(rng, "train") for _ in ours], opening, [rng.random() for _ in ours]
                )
            else:
                theirs = (peer_setup if role == "peer" else past_setup).sample(len(ours), "train")[
                    1
                ]
        tables = boards(ours, theirs, ("current", role))
        play(tables, actors, rng, critic=critic, sample=True)
        history_boards.extend(ours)
        rewards = torch.tensor([result(t, i % 2) for i, t in enumerate(tables)]).float()
        dist = torch.distributions.Categorical(logits=layout(seq))
        objective = dist.log_prob(seq).sum(1) * (
            rewards - rewards.mean()
        ) + 0.015 * dist.entropy().sum(1)
        setup_opt.zero_grad()
        (-objective.mean()).backward()
        nn.utils.clip_grad_norm_(layout.parameters(), 1, error_if_nonfinite=True)
        setup_opt.step()
        n, loss = update(actor, critic, opt, tables)
        count += n
        scores[role] += float((rewards + 1).sum() / 2)
        for t in tables:
            t.game += 64 * batch
            games.append(t.record())
    archive_cell, score = validate(actor, layout, base, opening, seed + 90000)
    stats = dict(
        generation=generation,
        arm=arm,
        index=index,
        parent=parent,
        donor=donor,
        peer=peer,
        history=history,
        cell=list(archive_cell),
        score=score,
        train=dict(scores),
        decisions=count,
        games=len(games),
        path=str(dest.relative_to(root)),
        seconds=round(monotonic() - start, 2),
    )
    log = dest.with_suffix(".jsonl")
    log.write_text("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in games))
    save(dest, dict(state=pack(actor, layout, critic), stats=stats))
    return stats


def next_parents(archive, generation, seed):
    rng = Random(seed + generation)
    elites = sorted(archive.values(), key=lambda r: (-r["score"], r["path"]))
    parents = [(e["path"], None) for e in elites[: SIZE // 2]]
    while len(parents) < SIZE:
        p = rng.choice(elites)
        d = rng.choice(elites)
        parents.append((p["path"], d["path"]))
    return parents


def run(base, initial, out, seed, workers, generations, batches, strategy=False):
    if batches < 4 or batches % 4 or generations < 1:
        raise ValueError("positive balanced generations required")
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    cfg = dict(
        base=sha256(base.read_bytes()).hexdigest(),
        setup=sha256(initial.read_bytes()).hexdigest(),
        seed=seed,
        batches=batches,
        size=SIZE,
    )
    if strategy:
        cfg["strategy"] = True
    config = out / "config.json"
    if config.exists():
        if json.loads(config.read_text()) != cfg:
            raise ValueError("incompatible resume")
    else:
        out.mkdir(parents=True, exist_ok=False)
        for arm in ARMS:
            (out / arm).mkdir()
        initialize(base, initial, out)
        config.write_text(json.dumps(cfg))
    initial_paths = [f"init{i}.pt" for i in range(SIZE)]
    previous = {arm: initial_paths for arm in ARMS}
    history = {arm: [initial_paths] for arm in ARMS}
    cuts = None
    archive = {}
    with ProcessPoolExecutor(workers) as executor:
        for g in range(1, generations + 1):
            jobs = []
            evo = next_parents(archive, g, seed) if archive and not strategy else None
            for i in range(SIZE):
                rng = Random(seed + g * 100 + i)
                other = (i + rng.randrange(1, SIZE)) % SIZE
                time = rng.randrange(g)
                slot = rng.randrange(SIZE)
                for arm in ARMS:
                    parent, donor = evo[i] if evo and arm == "evo" else (previous[arm][i], None)
                    opponent = history[arm][time][slot]
                    if strategy and arm == "evo" and archive:
                        league = list(archive.values())
                        donor = rng.choice(league)["path"]
                        opponent = rng.choice(league)["path"]
                    jobs.append(
                        (
                            out,
                            base,
                            arm,
                            g,
                            i,
                            seed,
                            batches,
                            parent,
                            donor,
                            previous[arm][other],
                            opponent,
                        )
                    )
            rows = [
                future.result()
                for future in as_completed([executor.submit(worker, j, strategy) for j in jobs])
            ]
            rows.sort(key=lambda r: (r["arm"], r["index"]))
            for arm in ARMS:
                previous[arm] = [r["path"] for r in rows if r["arm"] == arm]
                history[arm].append(previous[arm])
            extra = {}
            if strategy:
                extra = archive_step(out, rows, archive, cuts, seed, g)
                cuts = extra["cuts"]
            else:
                for r in rows:
                    if r["arm"] == "evo":
                        k = tuple(r["cell"])
                        if k not in archive or r["score"] > archive[k]["score"]:
                            archive[k] = r
            report = dict(rows=rows, archive=list(archive.values()), **extra)
            (out / f"g{g:02}.json").write_text(json.dumps(report, indent=2))
            print(
                g,
                len(archive),
                [(arm, mean(r["score"] for r in rows if r["arm"] == arm)) for arm in ARMS],
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("base", "initial", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--seed", type=int, default=429001)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--generations", type=int, default=10)
    parser.add_argument("--batches", type=int, default=8)
    parser.add_argument("--strategy", action="store_true")
    run(**vars(parser.parse_args()))
