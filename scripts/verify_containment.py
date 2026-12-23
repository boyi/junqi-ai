"""Audit a single endgame search switch on fresh paired duel records."""

import argparse
from collections import Counter
import json
from pathlib import Path
from random import Random
from statistics import mean

import torch

from junqi._engine import raids
from junqi.agents.inference import probabilities
from junqi.duel import paired_ci
from junqi.envs.game import deal, replay, rotate
from junqi.models.policy import encode, load_actor
from junqi.search.defences import evaluate, options
from junqi.search.containment import mobility_bounds
from junqi.search.endgame import mobile
from junqi.search.evidence import ORIGINS, Evidence
from junqi.search.guard import Guard
from junqi.search.paired import features, shortlist
from junqi.training.branches import decision
from junqi.training.storage import records
from scripts.check_draws import choose
from scripts.score_raids import estimate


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


@torch.no_grad()
def paired_decision(candidate, base, v, moves, *, require_accept=True):
    """Recover the ordered 016 shortlist and verify the required score gap."""
    e = Evidence(v.history)
    choices = shortlist(v, probabilities(base, v), Guard(v, e))
    if not choices or [m for m, _ in choices] != moves:
        raise ValueError("not the 016 shortlist")
    rows = base.search.distribution(e, v.history).tolist()
    x = features(base, v, e, rows, choices)
    scores = candidate.search.paired(x)
    if not scores[1] - scores[0] > candidate.search.margin:
        raise ValueError("paired margin not reached")
    result = dict(
        worlds=len(x), moves=moves, scores=scores.tolist(),
        threats=x[..., 1].mean(0).tolist(), short=x[..., -2].mean(0).tolist(),
    )
    if candidate.search.confirm:
        from junqi.search.confirm import confirmation

        check = confirmation(base, v, e, rows, moves, result["threats"])
        if require_accept and not check["accept"]:
            raise ValueError("unconfirmed change")
        result["confirmation"] = check
    return result


@torch.no_grad()
def defence_decision(candidate, base, v):
    """Rebuild the full allowed set, including actions with zero visits."""
    weights = probabilities(base, v)
    if weights.count(max(weights)) != 1:
        return
    original = v.actions[weights.index(max(weights))]
    e = Evidence(v.history)
    g = Guard(v, e)
    rows = base.search.distribution(e, v.history).tolist()
    by_token = dict(zip(ORIGINS, rows, strict=True))
    breaches = set()
    g.exposure(v, {i: by_token[t] for i, t in e.at.items()}, breaches=breaches)
    prior = base(encode([v], informed=True)).softmax(1)[0].tolist()
    moves = options(v, g, breaches)
    args = candidate.search.defences, base.search.value, v, prior, original, e, rows, moves
    if candidate.search.relay:
        from junqi.search.defences import sample
        from junqi.search.relay import propose

        info = propose(*args, list(sample(v, e, rows)))
    else:
        info = evaluate(*args)
    if info:
        info["weight"] = weights[v.actions.index(info["moves"][1])]
    return info


def attack_decision(actor, v, original):
    """Recompute the intervention without exposing either side's referee."""
    from junqi.search.attack import intervention

    e = Evidence(v.history)
    guard = Guard(v, e)
    breaches = set()
    guard.exposure(v, None, breaches=breaches)
    rows = actor.search.distribution(e, v.history).tolist()
    return intervention(v, original, e, rows, guard, breaches, conditional=actor.search.conditional,
                        blockade=actor.search.blockade)


def divergence(a, b, candidate, base, switch="contain"):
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
        if v != decision(b, k) or (switch == "contain" and not 24 <= v.quiet <= 67):
            raise ValueError("unexpected divergence")
        for actor, event in ((candidate, x), (base, y)):
            if choose(actor, v) != rotate(event[1:3], side):
                raise ValueError("policy mismatch at first divergence")
        if switch in ("stratify", "paired", "confirm", "defences", "relay", "balanced", "pooled",
                      "combined", "forcing", "attack", "follow", "blockade"):
            moves = [rotate(ev[1:3], side) for ev in (y, x)]
            if switch in ("forcing", "attack", "follow", "blockade"):
                details = attack_decision(candidate, v, moves[0])
                if not details or details["moves"] != moves:
                    raise ValueError("attack search did not reproduce the switch")
                left = len(a["events"]) - k
                if details["depth"] and (left >= 2 * details["depth"] or a["result"][0] != side):
                    raise ValueError("unfulfilled public proof")
                details.update(left=left, won=a["result"][0] == side)
            elif switch in ("defences", "relay"):
                details = defence_decision(candidate, base, v)
                if not details or not details["accept"] or details["moves"] != moves:
                    raise ValueError("defence comparison did not reproduce the switch")
            elif switch in ("combined", "balanced", "pooled"):
                # Either defence pass can change. Record both final choices.
                details = dict(moves=moves)
            elif switch in ("paired", "confirm"):
                details = paired_decision(candidate, base, v, moves)
            else:
                report = estimate(candidate.search, v)
                if report is None:
                    raise ValueError("no stratified decision at divergence")
                _, predictions, budget = report
                risks = {key: [scores[m] for m in moves] for key, scores in predictions.items()}
                details = dict(worlds=budget, moves=moves, risks=risks)
            # Compare the predictions with the actual raid only after both
            # policies and the calibration control have been run.
            board = replay(a, k).get_global_state()[0]
            if side:
                board = [-r for r in board[::-1]]
            if switch in ("relay", "balanced", "pooled", "forcing", "attack", "follow", "blockade"):
                from junqi._engine import relays

                details["actual_relay"] = relays(board, v.quiet, moves)
            return dict(
                game=a["game"], ply=k + 1, quiet=v.quiet,
                actual=raids(board, v.quiet, moves), **details,
            )
        lo, hi = mobility_bounds(Evidence(v.history))
        actual = mobile(replay(a, k).get_global_state()[0], 1 - side)
        if not (lo <= actual <= hi <= 2 and mobile(v.board, 0) > hi):
            raise ValueError("inconsistent public mobility bound")
        return dict(game=a["game"], ply=k + 1, quiet=v.quiet, active=actual, upper=hi)
    return None


def compare(candidate, base, runs, against_rule, seed, switch="contain"):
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
            change = divergence(a, b, candidate, base, switch)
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


def load_pair(candidate, base, switch="contain"):
    """Ensure the weights and every other search setting are frozen."""
    new = torch.load(candidate, map_location="cpu", weights_only=True)
    old = torch.load(base, map_location="cpu", weights_only=True)
    if switch == "follow":
        if new.pop("blockade", None) is not True or old.pop("blockade", False):
            raise ValueError("expected additional blockade follow-up")
        switch = "attack"
    if switch == "attack":
        if new.pop("conditional", None) is not True or old.pop("conditional", False):
            raise ValueError("expected additional conditional search")
        switch = "forcing"
    if switch in ("defences", "combined"):
        if "defences" not in new or "defences" in old:
            raise ValueError("expected a defence candidate and an unmodified control")
        new.pop("defences")
    if switch in ("paired", "confirm", "combined"):
        if switch in ("confirm", "combined") and new.pop("confirm", None) is not True:
            raise ValueError("expected independent confirmation")
        if "paired" not in new or "paired" in old:
            raise ValueError("expected a paired candidate and a control with paired value off")
        for field in ("paired", "paired_margin", "paired_epoch"):
            new.pop(field, None)
    elif switch != "defences":
        name = {
            "contain": "containment", "stratify": "stratification",
            "relay": "relay", "balanced": "balanced", "pooled": "pooled", "forcing": "forcing",
            "blockade": "blockade",
        }[switch]
        if new.pop(switch, None) is not True or old.pop(switch, False):
            raise ValueError(f"expected a {name} candidate and a control with {name} off")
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
    parser.add_argument(
        "--switch", choices=("contain", "stratify", "paired", "confirm", "defences", "relay", "balanced",
                             "pooled", "combined", "forcing", "attack", "follow", "blockade"),
        default="contain",
    )
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    candidate, base = load_pair(args.candidate, args.base, args.switch)
    stats = compare(candidate, base, args.run, args.against_rule, args.seed, args.switch)
    print(json.dumps(stats, indent=2))
