"""Compare masked top-one guesses on 031 control games, one start per board."""

from collections import deque
import json
from pathlib import Path
import sys

import torch
from junqi.models.policy import encode
from junqi.search.evidence import Evidence, ORIGINS
from junqi.training.branches import decision
from junqi.training.storage import records
from scripts.formation_belief import Belief, inputs
from scripts.scale_eval import read


@torch.no_grad()
def measure(base, weights, folder):
    torch.set_num_threads(1)
    actor = read(base)[0]
    model = Belief()
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    report = {}
    for opponent in ("a", "b"):
        past = deque(maxlen=32)
        views = []
        xs = []
        labels = []
        for path in sorted(folder.glob(f"*-{opponent}-control.jsonl")):
            for r in records(path):
                if r["first"] or len(r["events"]) <= 20:
                    continue
                v = decision(r, 20)
                e = Evidence(v.history)
                avg = torch.stack(list(past)).mean(0) if past else torch.zeros(25, 12)
                x = torch.tensor(inputs(e, avg.tolist()))
                allowed = x[:, :12]
                past.append(allowed / allowed.sum(1, keepdim=True))
                views.append(v)
                xs.append(x)
                labels.append([-r["initial"][t] - 1 for t in ORIGINS])
        x = torch.stack(xs)
        valid = (x[:, :, 15] > 0) & (x[:, :, :12].sum(2) > 1)
        truth = torch.tensor(labels)
        previous = []
        for start in range(0, len(views), 128):
            previous.append(actor.ranks(encode(views[start : start + 128], informed=True)))
        logits = torch.cat(previous).gather(
            1, (x[:, :, 12] * 60).round().long().clamp_max(59)[:, :, None].expand(-1, -1, 12)
        )
        preds = {"base": logits.masked_fill(x[:, :, :12] == 0, -torch.inf), "new": model(x)[0]}
        x[:, :, 16:] = 0
        preds["no_history"] = model(x)[0]
        report[opponent] = dict(
            games=len(views),
            tokens=int(valid.sum()),
            hits={k: int(((p.argmax(-1) == truth) & valid).sum()) for k, p in preds.items()},
        )
    return report


if __name__ == "__main__":
    print(json.dumps(measure(*map(Path, sys.argv[1:]))))
