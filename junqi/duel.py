"""Pair by formation AND starting color. Swap the two policies only."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import time

import numpy as np
import torch

from junqi.agents.baselines import threats
from junqi.envs.game import LAYOUTS, Memory, deal, private_setup, rotate
from junqi.models.policy import load_actor
from junqi.training.games import Table, play
from junqi.training.storage import append, version


def errors(t, side, counts, misses):
    mem = Memory(private_setup(t.initial, side), side, t.first)
    for ply, event in enumerate(t.events):
        if event[0] == side:
            v = mem.decision()
            i, j = rotate(event[1:3], side)
            danger = threats(v)
            win = [b for _, b in v.actions if v.board[b] == -12]
            opportunities = {}
            if win:
                opportunities["flag"] = j not in win
            elif any(b in danger for _, b in v.actions):
                opportunities["defend"] = j not in danger
            if ply >= 2 and t.result[1] == "quiet":
                opportunities["reverse_on_draw"] = event[1:3] == t.events[ply - 2][1:3][::-1]
            for kind, missed in opportunities.items():
                counts[kind] += 1
                if missed:
                    misses.append(dict(game=t.game, ply=ply, kind=kind))
        mem.push(event)


def paired_ci(scores, seed):
    pairs = np.array(scores).reshape(-1, 2).mean(axis=1)
    rng = np.random.default_rng(seed)
    means = rng.choice(pairs, (5000, len(pairs))).mean(axis=1)
    return np.quantile(means, [0.025, 0.975]).tolist()


def duel(
    agent_a, agent_b, games, seed, out, split="dev", sample=False, red="random", black="random"
):
    if games <= 0 or games % 2:
        raise ValueError("positive even game count required")
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise ValueError("use a new output directory")
    out.mkdir(parents=True, exist_ok=True)
    draws, actions = random.Random(seed), random.Random(seed + 1)
    models, labels = {}, []
    for label, name in zip(("a", "b"), (agent_a, agent_b)):
        if name in ("random", "rule"):
            labels.append(name)
        else:
            models[label] = load_actor(name)
            labels.append(label)
    scores, misses = [], []
    reasons, counts = Counter(), Counter()
    groups = defaultdict(list)
    total = 0
    start = time.monotonic()
    for offset in range(0, games, 32):
        batch = []
        for i in range(offset // 2, min(offset + 32, games) // 2):
            board = deal(draws, split, red, black)
            for side in (0, 1):
                players = (labels[side], labels[1 - side])
                batch.append(Table(2 * i + side + 1, board, i % 2, players))
        play(batch, models, actions, sample=sample)
        append(out / "replay.jsonl", [t.record() for t in batch])
        for t in batch:
            side = (t.game - 1) % 2
            winner, reason = t.result
            score = 0.5 if winner == 2 else float(winner == side)
            scores.append(score)
            groups["first" if side == t.first else "second"].append(score)
            groups["black" if side else "red"].append(score)
            flag = t.initial.index(-12 if side else 12)
            groups["left" if (59 - flag if side else flag) == 56 else "right"].append(score)
            reasons[reason] += 1
            total += len(t.events)
            errors(t, side, counts, misses)
    stats = dict(
        a=str(agent_a),
        b=str(agent_b),
        seed=seed,
        split=split,
        sample=sample,
        red=red,
        black=black,
        games=games,
        code=version(),
        win=scores.count(1.0),
        draw=scores.count(0.5),
        loss=scores.count(0.0),
        score=sum(scores) / games,
        ci95=paired_ci(scores, seed),
        mean_plies=total / games,
        outcomes=reasons,
        seconds=time.monotonic() - start,
        opportunities=counts,
        errors=Counter(x["kind"] for x in misses),
        groups={k: dict(n=len(v), score=sum(v) / len(v)) for k, v in groups.items()},
    )
    append(out / "mistakes.jsonl", misses)
    (out / "evaluation.json").write_text(json.dumps(stats, indent=2))
    (out / "report.md").write_text(
        f"# {agent_a} vs {agent_b}\n\n"
        f"{games // 2} 组同阵换边，胜 {stats['win']}，和 {stats['draw']}，负 {stats['loss']}。"
        f"得分率 {stats['score']:.2%}，分组重采样 95% 区间 "
        f"[{stats['ci95'][0]:.2%}, {stats['ci95'][1]:.2%}]。\n"
    )
    return stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent-a", required=True)
    parser.add_argument("--agent-b", required=True)
    parser.add_argument("--games", type=int, default=64)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=10001)
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--red", choices=LAYOUTS, default="random")
    parser.add_argument("--black", choices=LAYOUTS, default="random")
    print(json.dumps(duel(**vars(parser.parse_args())), indent=2))


if __name__ == "__main__":
    main()
