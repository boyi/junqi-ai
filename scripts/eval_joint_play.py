"""Paired ablations on fresh boards, against ordinary and adapted opponents."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np
import torch

from junqi.envs.game import replay
from junqi.models.policy import load_actor
from junqi.training.games import Table, play
from junqi.training.storage import append
from scripts.joint_play import BASE, Joint, Opening, candidates, result
from scripts.layout_league import sample_half
from scripts.layout_memory import Remember


def select(pools, opening, draws):
    probs = opening(torch.tensor(pools)).softmax(-1)
    indices = (probs.cumsum(-1) < torch.tensor(draws)[:, None]).sum(-1).clamp_max(7)
    return [p[i] for p, i in zip(pools, indices.tolist(), strict=True)]


def summarize(scores, seed):
    def interval(changes):
        # Both starts share a board. Sixteen boards share an opponent history.
        blocks = np.array(changes).reshape(-1, 32).mean(1)
        rng = np.random.default_rng(seed)
        means = rng.choice(blocks, (5000, len(blocks))).mean(1)
        return np.quantile(means, [0.025, 0.975]).tolist()

    report = {}
    for name, values in scores.items():
        report[name] = dict(
            score=mean(values),
            interval=interval(values),
            wins=values.count(1),
            draws=values.count(0.5),
            losses=values.count(0),
        )
    for a, b in [
        ("full", "base"),
        ("full", "screen"),
        ("full", "uniform"),
        ("full", "no_rank"),
        ("full", "no_play"),
        ("aware", "full"),
        ("aware", "aware_base"),
        ("aware_screen", "aware_base"),
    ]:
        changes = [x - y for x, y in zip(scores[a], scores[b], strict=True)]
        report[f"{a}-{b}"] = dict(delta=mean(changes), interval=interval(changes))
    return report


@torch.no_grad()
def evaluate(path, out, pairs, seed):
    if pairs < 32 or pairs % 16:
        raise ValueError("use at least two complete history blocks")
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = Random(seed)
    data = torch.load(path, weights_only=True, map_location="cpu")
    joint, opening, original = Joint(), Opening(), load_actor(BASE)
    joint.load_state_dict(data["actor"])
    opening.load_state_dict(data["opening"])
    no_rank = deepcopy(joint)
    no_rank.use_ranks = False
    no_play = deepcopy(joint)
    no_play.load_state_dict(original.state_dict(), strict=False)
    out.mkdir(parents=True, exist_ok=False)
    scores = {}
    for offset in range(0, pairs, 16):
        training = [candidates(rng, "train") for _ in range(100)]
        histories = {
            "screen": [p[0] for p in training],
            "learned": select(training, opening, [rng.random() for _ in training]),
        }
        models = dict(base=original, full=joint, no_rank=no_rank, no_play=no_play)
        for name, history in histories.items():
            familiar = deepcopy(original)
            familiar.search = Remember(history)
            models[name] = familiar
        pools = [candidates(rng, "test") for _ in range(16)]
        draws = [rng.random() for _ in pools]
        layouts = dict(
            screen=[p[0] for p in pools],
            uniform=[p[int(u * 8)] for p, u in zip(pools, draws)],
            learned=select(pools, opening, draws),
        )
        opponents = [sample_half(rng, "test", ("screen",)) for _ in pools]
        conditions = {
            "base": ("screen", "base", "base"),
            "full": ("learned", "full", "base"),
            "screen": ("screen", "full", "base"),
            "uniform": ("uniform", "full", "base"),
            "no_rank": ("learned", "no_rank", "base"),
            "no_play": ("learned", "no_play", "base"),
            "aware": ("learned", "full", "learned"),
            "aware_screen": ("screen", "full", "screen"),
            "aware_base": ("screen", "base", "screen"),
        }
        for name, (layout, actor, adversary) in conditions.items():
            tables = []
            for own, enemy in zip(layouts[layout], opponents, strict=True):
                board = [-x for x in enemy[::-1]] + own
                for first in (0, 1):
                    tables.append(
                        Table(2 * offset + len(tables) + 1, board.copy(), first, (actor, adversary))
                    )
            play(tables, models, rng)
            for table in tables:
                replay(table.record())
                scores.setdefault(name, []).append((result(table, 0) + 1) / 2)
            append(out / f"{name}.jsonl", [t.record() for t in tables])
        print(offset + 16, flush=True)
    report = summarize(scores, seed)
    (out / "results.json").write_text(
        json.dumps(dict(path=str(path), pairs=pairs, seed=seed, results=report), indent=2)
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pairs", type=int, default=256)
    parser.add_argument("--seed", type=int, default=426201)
    evaluate(**vars(parser.parse_args()))
