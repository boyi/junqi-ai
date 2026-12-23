"""Audit a deterministic containment ablation on fresh paired duel records."""

import argparse
from collections import Counter
import json
from pathlib import Path
from random import Random
from statistics import mean

import torch

from junqi.duel import paired_ci
from junqi.envs.game import deal, replay, rotate
from junqi.models.policy import load_actor
from junqi.search.containment import mobility_bounds
from junqi.search.endgame import mobile
from junqi.search.evidence import Evidence
from junqi.training.branches import decision
from junqi.training.storage import records
from scripts.check_draws import choose


def scores(games):
    return [
        0.5 if r["result"][0] == 2 else int(r["players"][r["result"][0]] == "a")
        for r in games
    ]


def check_pair(left, right, board, index, opponent):
    """The only intervention inside a pair is swapping players."""
    for seat, game in enumerate((left, right)):
        names = ["a", opponent] if not seat else [opponent, "a"]
        if (
            game["initial"] != board or game["first"] != index % 2
            or game["players"] != names or game["game"] != 2 * index + seat + 1
        ):
            raise ValueError("board, initiative, game number or players changed")
        replay(game)


def read_run(folder, opponent):
    config = json.loads((folder / "evaluation.json").read_text())
    games = list(records(folder / "replay.jsonl"))
    if (
        config["split"] != "test" or config["sample"]
        or not games or len(games) % 2 or len(games) != config["games"]
    ):
        raise ValueError("expected complete deterministic test pairs")
    rng = Random(config["seed"])
    for i in range(0, len(games), 2):
        board = deal(rng, "test", config["red"], config["black"])
        check_pair(games[i], games[i + 1], board, i // 2, opponent)
    if mean(scores(games)) != config["score"]:
        raise ValueError("recorded score mismatch")
    return games, config["code"]


def divergence(a, b, candidate, base):
    """Recreate both decisions from the same prefix before comparing to truth."""
    for k, (x, y) in enumerate(zip(a["events"], b["events"], strict=True)):
        if x == y:
            continue
        side = x[0]
        if side != y[0] or a["players"][side] == "rule":
            raise ValueError("unexpected player at first divergence")
        if a["players"][side] == "b":
            a, b, x, y = b, a, y, x
        v = decision(a, k)
        if v != decision(b, k) or not 24 <= v.quiet <= 67:
            raise ValueError("unexpected divergence")
        for actor, event in ((candidate, x), (base, y)):
            if choose(actor, v) != rotate(event[1:3], side):
                raise ValueError("policy mismatch at first divergence")
        lo, hi = mobility_bounds(Evidence(v.history))
        actual = mobile(replay(a, k).get_global_state()[0], 1 - side)
        if not (lo <= actual <= hi <= 2 and mobile(v.board, 0) > hi):
            raise ValueError("inconsistent public mobility bound")
        return dict(game=a["game"], ply=k + 1, quiet=v.quiet, active=actual, upper=hi)
    return None


def compare(candidate, base, runs, against_rule, seed):
    totals, boards, versions, deltas, points, changes = Counter(), set(), set(), [], [], []
    for paths in runs:
        if len(paths) != (2 if against_rule else 1):
            raise ValueError("supply each candidate run followed by its rule control if applicable")
        games, code = read_run(paths[0], "rule" if against_rule else "b")
        versions.add(code)
        for game in games[::2]:
            board = tuple(game["initial"])
            if board in boards:
                raise ValueError("repeated opening")
            boards.add(board)
        points.extend(scores(games))
        if against_rule:
            old, code = read_run(paths[1], "rule")
            versions.add(code)
            if len(old) != len(games) or any(
                a["initial"] != b["initial"] for a, b in zip(games, old, strict=True)
            ):
                raise ValueError("unpaired control")
            deltas.extend(x - y for x, y in zip(scores(games), scores(old), strict=True))
            cases = zip(games, old, strict=True)
        else:
            cases = zip(games[::2], games[1::2], strict=True)
        for a, b in cases:
            if a["events"] == b["events"]:
                continue
            change = divergence(a, b, candidate, base)
            change["folder"] = str(paths[0])
            change["delta"] = (
                scores([a])[0] - scores([b])[0] if against_rule else sum(scores([a, b])) - 1
            )
            totals[change["delta"]] += 1
            changes.append(change)
    if len(versions) != 1:
        raise ValueError("mixed versions")
    results = dict(
        code=versions.pop(), pairs=len(boards), wdl=[points.count(x) for x in (1, 0.5, 0)],
        score=mean(points), ci95=paired_ci(points, seed), changes=changes, by_delta=dict(totals),
    )
    if against_rule:
        results.update(delta=mean(deltas), delta_ci95=paired_ci(deltas, seed))
    return results


def load_pair(candidate, base):
    """Ensure the weights and every other search setting are frozen."""
    new = torch.load(candidate, map_location="cpu", weights_only=True)
    old = torch.load(base, map_location="cpu", weights_only=True)
    if new.pop("contain", None) is not True or old.pop("contain", False):
        raise ValueError("expected a containment candidate and a control with containment off")
    if old.get("kind") != "endgame":
        raise ValueError("expected an endgame search policy")
    if new.keys() != old.keys():
        raise ValueError("different checkpoint fields")
    for key, value in old.items():
        if isinstance(value, (dict, torch.Tensor)):
            torch.testing.assert_close(new[key], value, rtol=0, atol=0)
        elif new[key] != value:
            raise ValueError(f"different setting: {key}")
    return load_actor(candidate), load_actor(base)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--run", action="append", nargs="+", type=Path, required=True)
    parser.add_argument("--against-rule", action="store_true")
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    candidate, base = load_pair(args.candidate, args.base)
    print(json.dumps(compare(candidate, base, args.run, args.against_rule, args.seed), indent=2))
