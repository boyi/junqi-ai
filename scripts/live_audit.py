"""Paired first differences. Only the postgame scorer has the hidden referee board."""

import json
from pathlib import Path
import sys

import torch
from junqi.envs.game import replay
from junqi.models.policy import encode
from junqi.search.evidence import Evidence, combat
from junqi.training.branches import decision
from junqi.training.storage import records
from scripts.live_belief import Belief, EMPTY, enrich, inputs
from scripts.scale_eval import read
from scripts.worlds import KINDS, candidate


def pairs(folder, ref, mode):
    files = sorted(folder.glob(f"*-{ref}.jsonl"))
    for path in files:
        other = path.with_name(path.name.replace(ref, mode))
        for a, b in zip(records(path), records(other), strict=True):
            if a["initial"] != b["initial"] or a["first"] != b["first"]:
                raise ValueError("unpaired opening")
            for ply, (x, y) in enumerate(zip(a["events"], b["events"])):
                if x == y:
                    continue
                if x[0] or y[0]:
                    raise ValueError("opponent diverged first")
                score = (1, 0, 0.5)
                gain = score[b["result"][0]] - score[a["result"][0]]
                yield (
                    decision(a, ply),
                    [tuple(x[1:3]), tuple(y[1:3])],
                    gain,
                    replay(a, ply).get_global_state()[0],
                )
                break
            else:
                if a["events"] != b["events"] or a["result"] != b["result"]:
                    raise ValueError("truncated pair")
                yield None


@torch.no_grad()
def audit(folder, actor, model, ref, mode):
    report = {k: dict(changed=0, gain=0) for k in KINDS}
    total = 0
    changes = []
    for row in pairs(folder, ref, mode):
        total += 1
        if row:
            changes.append(row)
    errors = [0.0, 0.0]
    attacks = 0
    for start in range(0, len(changes), 128):
        group = changes[start : start + 128]
        p = actor(encode([r[0] for r in group], informed=True)).softmax(1).tolist()
        evidence = [Evidence(r[0].history) for r in group]
        ranks = model(torch.tensor([inputs(e, EMPTY) for e in evidence]))[0].softmax(2)
        for (v, moves, gain, truth), prior, e, rank in zip(group, p, evidence, ranks, strict=True):
            pair = candidate(v, prior[: len(v.actions)])
            if pair is None or {v.actions[i] for i in pair[1]} != set(moves):
                raise ValueError("unexpected first difference")
            cat = report[pair[0]]
            cat["changed"] += 1
            cat["gain"] += gain
            for i, j in moves:
                if v.board[j] >= 0:
                    continue
                result = combat(v.board[i], -truth[j])
                attacks += 1
                for idx, dist in enumerate((None, rank)):
                    probs = enrich(v, [(i, j)], e, dist)[12:16]
                    errors[idx] += sum((p - int(k == result)) ** 2 for k, p in enumerate(probs, 1))
    key = f"{mode}-{ref}"
    expected = json.loads((folder / "results.json").read_text())["ab"][key]["score"]
    if not total or abs(sum(c["gain"] for c in report.values()) / total - expected) > 1e-9:
        raise ValueError("unreconciled scores")
    return dict(
        key=key,
        pairs=total,
        report=report,
        attacks=attacks,
        brier=[x / attacks for x in errors] if attacks else None,
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    base, root, out = map(Path, sys.argv[1:])
    actor = read(base)[0]
    model = Belief()
    model.load_state_dict(torch.load(root / "belief.pt", weights_only=True, map_location="cpu"))
    for ref, mode in (("baseline", "uniform"), ("baseline", "learned"), ("uniform", "learned")):
        print(json.dumps(audit(out, actor, model, ref, mode)), flush=True)
