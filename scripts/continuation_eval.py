"""Evaluate the locked readouts on full games and regenerate matched fast labels."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from junqi.envs.game import bucket
from junqi.formation_pool import SPLITS
from junqi.models import regroup_value as model
from junqi.models.regroup import restore
from scripts import continuation_games as games
from scripts import fit_continuation as fit
from scripts import regroup_fresh as fresh
from scripts import regroup_search as search
from scripts import regroup_transfer as transfer
from scripts.crossed_pairs import identity
from scripts.flag_probe_trial import play

POOLS = Path("configs/formation121.json")
SEED = 4501126
COUNT = 24


def validate(rows, jobs):
    seen = set()
    for i, (row, job) in enumerate(zip(rows, jobs, strict=True)):
        n, name, board, first = job
        if (row["n"], row["name"], row["board"], row["first"]) != job:
            raise ValueError("incorrect test schedule")
        if (n, name, first) != (i // 4, ("web", "p4")[(i // 2) % 2], i % 2):
            raise ValueError("expected two initiatives for each of two armies")
        own, rival = games.halves(board)
        if i % 4 == 0:
            enemy = rival
        if rival != enemy:
            raise ValueError("rival changed")
        if first == 1 and board != rows[i - 1]["board"]:
            raise ValueError("changed opening")
        if first == 0:
            for half in [own] if i % 4 else [own, rival]:
                key = identity(half)
                if bucket(half) not in SPLITS["test"] or key in seen:
                    raise ValueError("wrong partition or repeated test layout")
                seen.add(key)
    if not rows or len(rows) % 4:
        raise ValueError("incomplete groups")
    return seen


def readers(state):
    net = model.encoder()
    return {mode: model.Value(state, mode, net=net) for mode in model.MODES}


def picks(pair, staged, heads, old):
    if pair is None:
        return dict.fromkeys(
            (
                "124",
                "always",
                "staged",
                "125",
                "fast",
                "searched",
                "fast_safe",
                "searched_safe",
            ),
            False,
        )
    chosen = {"124": False, "always": True, "staged": staged, "125": old.prefer(pair)}
    for name, head in heads.items():
        q, se = head.score(pair)
        chosen[name] = q > 0
        chosen[name + "_safe"] = q > se
    return chosen


def assess(row, actor, heads, old):
    board, first = row["board"], row["first"]
    events, score = row["events"], row["score"]
    d = row.get("case")
    if d is None:
        if row["after"] != score or "line" in row:
            raise ValueError("unexpected alternative")
        control = fit.replay(board, first, events)
        if not control.is_terminal() or (control.get_rewards()[0] + 1) / 2 != score:
            raise ValueError("bad control")
        return picks(None, False, heads, old), None
    prefix = events[: d["t"]]
    pair = fit.public_case(actor, board, first, prefix, d)
    chosen = picks(pair, d["staged"], heads, old)
    args = board, first, prefix, d["moves"]
    y = fit.reward(*args, [(events, score), (row["line"], row["after"])])
    plain = games.branches(*args)
    if plain != games.branches(*args, seat=1):
        raise ValueError("fast continuation changed after rotation")
    return chosen, (fit.reward(*args, plain), y)


def score(rows, decisions):
    ref = np.array([r["score"] for r in rows])
    after = np.array([r["after"] for r in rows])
    return {
        name: np.where([p[name] for p in decisions], after, ref)
        for name in decisions[0]
    }


def summary(a, b):
    """Resample opponent groups, including both own arms and both initiatives."""
    diff = a - b
    group = diff.reshape(-1, 4).mean(1)
    if len(group) < 2:
        raise ValueError("need multiple groups")
    rng = np.random.default_rng(12601)
    draws = rng.choice(group, (10000, len(group))).mean(1)
    omit = (group.sum() - group) / (len(group) - 1)
    return {
        "gain": float(diff.sum()),
        "better": int((diff > 0).sum()),
        "worse": int((diff < 0).sum()),
        "pp": round(float(diff.mean() * 100), 3),
        "interval": np.round(100 * np.quantile(draws, [0.025, 0.975]), 3).tolist(),
        "omit": np.round([100 * omit.min(), 100 * omit.max()], 3).tolist(),
    }


def verify_live(row, head, swap):
    """Check that running the learned policy directly reproduces the selected line."""
    expected = (row["line"], row["after"]) if swap else (row["events"], row["score"])
    for seat in (0, 1):
        player = search.Trial(search.reserve.player, head, mode="learned")
        actual = play(player, row["board"], row["first"], seat)
        trace = json.loads(json.dumps(player.trace))
        if actual != expected or trace != ([row["case"]] if "case" in row else []):
            raise ValueError("live policy and recorded comparison disagree")


def sensitivity(training, rows, heads):
    """Audit influence after evaluation. No refit can determine a played move."""
    with training.open() as f:
        train = [r for r in map(json.loads, f) if r["case"]]
    net = heads["searched"].net
    x, sign = model.differences(net, [r["case"]["x"] for r in train])
    if not (sign == 1).all():
        raise ValueError("reversed training actions")
    y = np.array([[r[m][1][1] - r[m][0][1] for m in model.MODES] for r in train])
    pairs = [r["case"]["x"] for r in rows if "case" in r]
    if not pairs:
        return
    test, _ = model.differences(net, pairs)

    def predict(a, b):
        center, scale, w = model.estimate(a, b)
        return model.design(test, center, scale) @ w

    q = predict(x, y)
    expected = np.array([[heads[m].score(p)[0] for m in model.MODES] for p in pairs])
    if not np.allclose(q, expected, rtol=1e-7, atol=1e-8):
        raise ValueError("training and tested models disagree")
    omitted = []
    for j in range(len(x)):
        keep = np.arange(len(x)) != j
        omitted.append(predict(x[keep], y[keep]))
    changes = np.any((np.asarray(omitted) > 0) != (q > 0), axis=0)
    print("decisions flipping under at least one omission", changes.sum(0))


@torch.no_grad()
def run(path, weights, verify, training=None):
    transfer.setup()
    with path.open() as f:
        rows = list(map(json.loads, f))
    validate(rows, fresh.schedule(POOLS, SEED, COUNT))
    heads = readers(json.loads(weights.read_text()))
    old = restore(json.loads(model.ENCODER.read_text()))
    decisions = []
    gains = []
    for i, r in enumerate(rows, 1):
        chosen, pair = assess(r, search.reserve.player.actor, heads, old)
        decisions.append(chosen)
        if pair is not None:
            gains.append(pair)
            print(
                "fork", i, r["case"]["t"] + 1, *pair, chosen["fast"], chosen["searched"]
            )
    if gains:
        print("disagreement", fit.disagreement(gains))
    scores = score(rows, decisions)
    for name, a in scores.items():
        print(
            name,
            sum(int(p[name]) for p in decisions),
            [int((a == v).sum()) for v in (1, 0.5, 0)],
            a.sum(),
            summary(a, scores["124"]),
        )
    print("primary", summary(scores["searched"], scores["fast"]), flush=True)
    if training is not None:
        sensitivity(training, rows, heads)
    for n in verify:
        if not 1 <= n <= len(rows):
            raise ValueError("unknown game")
        verify_live(rows[n - 1], heads["searched"], decisions[n - 1]["searched"])
        print("live", n, "both seats ok", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("--weights", type=Path, default=model.MODEL)
    p.add_argument("--verify", type=int, nargs="*", default=[])
    p.add_argument("--training", type=Path)
    run(**vars(p.parse_args()))
