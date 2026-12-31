"""Compare predicted and observed score changes for two moves at a common root."""

import argparse
from pathlib import Path

import numpy as np
import torch

from junqi.envs.game import private_setup, reconstruct
from junqi.models import position_net, position_value
from junqi.models.policy import load_actor
from junqi.search.value_search import forecast
from junqi.training.storage import records
from scripts.after_rows import grouped
from scripts.bomb_audit import branches
from scripts.search_labels import replay_line


def contrast(actor, nets, v, moves):
    x = torch.tensor([position_value.encode(v, m) for m in moves], dtype=torch.float32)
    basic, _ = position_net.predict(nets["basic"], x)
    contact, deaths = position_net.predict(nets["contact"], x)
    result = forecast(actor, nets["contact"], v, moves)
    if result is None:
        raise ValueError("incomplete matched draws")
    early, late = result
    return torch.stack(
        [s.mean(0) for s in (basic, contact, (early + late) / 2, early, late, deaths)]
    )


def pairs(sources, parent, main, trial, mode):
    for (n, row), a, b, c in zip(
        grouped(sources), records(parent), records(main), records(trial), strict=True
    ):
        for (f, p), board, ref, alt, z in branches(row, a, b, c, mode):
            if not alt:
                continue
            t = z["t"]
            v = reconstruct(private_setup(board, 0), 0, f ^ p, ref["events"][:t])
            moves = tuple(z["old"]), tuple(z["move"])
            scores = []
            for m, line in zip(moves, (ref, alt), strict=True):
                replay_line(
                    board, v, m, {"events": line["events"][t:], "score": line["score"]}
                )
                scores.append(line["score"])
            yield (n + 1, f, p, t + 1), v, moves, scores


def run(base, weights, sources, parent, main, trial, mode):
    torch.set_num_threads(1)
    actor = load_actor(base)
    nets = position_net.load(weights)
    changes = []
    for key, v, moves, scores in pairs(sources, parent, main, trial, mode):
        estimates = contrast(actor, nets, v, moves).numpy()
        gains = estimates[:, 1] - estimates[:, 0]
        change = scores[1] - scores[0]
        changes.append([change, *gains[:3]])
        print(*key, *moves, *scores, *np.round(gains, 4), flush=True)
    if not changes:
        print("no paired interventions")
        return
    obs, *pred = np.array(changes).T
    print(
        "paired",
        len(obs),
        "changed",
        int((obs != 0).sum()),
        "sum",
        obs.sum(),
        "zero MSE",
        np.mean(obs**2),
    )
    for label, x in zip(["summary", "direct", "lines"], pred, strict=True):
        print(
            label,
            "correct",
            int((x * obs > 0).sum()),
            "wrong",
            int((x * obs < 0).sum()),
            "MSE",
            float(np.mean((obs - x) ** 2)),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("base", "weights"):
        p.add_argument(name, type=Path)
    p.add_argument("sources", nargs="+", type=Path)
    for name in ("parent", "main", "trial"):
        p.add_argument(name, type=Path)
    p.add_argument("--mode", default="wait8")
    run(**vars(p.parse_args()))
