"""Reconstruct training observations and attribute each game's first divergence."""

import json
from pathlib import Path
import sys

import torch
from junqi.envs.game import bucket
from junqi.models.policy import encode
from junqi.search.tree import Simulation
from junqi.training.storage import records
from junqi.training.branches import decision
from scripts.worlds import KINDS, net, candidate
from scripts.scale_eval import read


def check(v, boards, real):
    if boards[0] != real or len({tuple(b) for b in boards}) != 3 or len(boards) != 3:
        raise ValueError("wrong source or repeated world")
    for b in boards:
        if max(bucket(b[30:]), bucket([-x for x in b[:30][::-1]])) >= 8:
            raise ValueError("partition violation")
        if Simulation(b, v.history).decision() != v:
            raise ValueError("world changed decision view")


@torch.no_grad()
def audit(root, games):
    torch.set_num_threads(1)
    source = json.loads((root / "source.json").read_text())
    data = list(records(games))
    valid = []
    counts = [[0, 0] for _ in range(3)]
    seen = set()
    for r in records(root / "rows.jsonl"):
        rec = data[r["game"] - 1]
        if rec["game"] != r["game"] or r["game"] in seen:
            raise ValueError("bad game ID")
        seen.add(r["game"])
        v = decision(rec, r["ply"])
        real = rec["initial"]
        if rec["events"][r["ply"]][0]:
            real = [-x for x in real[::-1]]
        check(v, r["boards"], real)
        for c, b in zip(counts, r["boards"], strict=True):
            c[0] += int(b[26] == b[28] == -1)
            c[1] += int(b[20:25].count(-10) == 2)
        if r["game"] > source["games"] * 7 // 8:
            valid.append(r)
    x = torch.tensor([r["x"] for r in valid], dtype=torch.float32)
    y = torch.tensor([r["scores"][0][1] - r["scores"][0][0] for r in valid])
    models = {}
    for mode in ("single", "multi"):
        model = net()
        model.load_state_dict(
            torch.load(root / f"{mode}.pt", weights_only=True, map_location="cpu")["weights"]
        )
        models[mode] = model(x).flatten()
    sizes = sorted({int((p > 0.04).sum()) for p in models.values()})
    print(
        json.dumps(
            dict(
                verified=len(seen),
                counts=counts,
                matched={
                    k: {m: float(y[p.topk(k).indices].sum()) for m, p in models.items()}
                    for k in sizes
                },
            )
        ),
        flush=True,
    )


@torch.no_grad()
def compare(base, folder, mode):
    torch.set_num_threads(1)
    actor = read(base)[0]
    report = {k: dict(changed=0, gain=0) for k in KINDS}
    pairs = 0
    views = []
    for p in sorted(folder.glob("*-control.jsonl")):
        q = p.with_name(p.name.replace("control", mode))
        for a, b in zip(records(p), records(q), strict=True):
            if (a["initial"], a["first"]) != (b["initial"], b["first"]):
                raise ValueError("unpaired")
            pairs += 1
            for ply, (old, new) in enumerate(zip(a["events"], b["events"])):
                if old == new:
                    continue
                if old[0] or new[0]:
                    raise ValueError("opponent diverged first")
                scores = (1, 0, 0.5)
                gain = scores[b["result"][0]] - scores[a["result"][0]]
                views.append((decision(a, ply), [old[1:3], new[1:3]], gain))
                break
            else:
                if a["events"] != b["events"] or a["result"] != b["result"]:
                    raise ValueError("incomplete transcript")
    for start in range(0, len(views), 128):
        batch = views[start : start + 128]
        probs = actor(encode([v for v, _, _ in batch], informed=True)).softmax(1).tolist()
        for (v, moves, gain), p in zip(batch, probs, strict=True):
            kind, ids = candidate(v, p[: len(v.actions)])
            if [list(v.actions[i]) for i in ids] != moves:
                raise ValueError("unexpected action")
            report[kind]["changed"] += 1
            report[kind]["gain"] += gain
    expected = json.loads((folder / "results.json").read_text())["ab"][mode + "-control"]["score"]
    if not pairs or abs(sum(r["gain"] for r in report.values()) / pairs - expected) > 1e-9:
        raise ValueError("score mismatch")
    print(json.dumps(dict(mode=mode, pairs=pairs, report=report)), flush=True)


if __name__ == "__main__":
    base, games, root, folder = map(Path, sys.argv[1:])
    audit(root, games)
    for mode in ("single", "multi"):
        compare(base, folder, mode)
