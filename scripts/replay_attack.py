"""Check the frozen 023 transcripts, then continue from the first changed action."""

import argparse
from collections import Counter
import json
from pathlib import Path

import torch

from junqi._engine import Game, forced_lines
from junqi.envs.game import Memory, private_setup, rotate
from junqi.search.attack import intervention, options, prove
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard
from scripts.check_draws import choose
from scripts.relay_replay import continuation
from scripts.verify_containment import load_pair, read_run


def proposal(actor, v, original, e, g, depth, choices):
    breaches = set()
    rows = None
    if not depth:
        if not options(v, g, breaches, original) and not (
            actor.search.blockade and options(v, g, breaches, original, remote=True)
        ):
            return
        g.exposure(v, None, breaches=breaches)
        rows = actor.search.distribution(e, v.history).tolist()
    elif original in choices:
        return
    return intervention(v, original, e, rows, g, breaches, conditional=True,
                        blockade=actor.search.blockade)


def retrospective(actor, base, opponent, game):
    side = game["players"].index("a")
    initial = game["initial"]
    memory = Memory(private_setup(initial, side), side, game["first"])
    referee = Game(initial, game["first"])
    counts = Counter()
    first = None
    for k, event in enumerate(game["events"]):
        if event[0] == side:
            v = memory.decision()
            original = rotate(event[1:3], side)
            e = Evidence(v.history)
            g = Guard(v, e)
            depth, choices = prove(v, g.known)
            counts["decisions"] += 1
            if depth:
                counts["proof"] += 1
            if first is None:
                info = proposal(actor, v, original, e, g, depth, choices)
                if info:
                    if [choose(a, v) for a in (base, actor)] != info["moves"]:
                        raise ValueError("historical intervention failed to reproduce")
                    first = (v, dict(ply=k + 1, **info))
            # An intentionally privileged diagnostic, never used for proposals.
            board = referee.get_global_state()[0]
            if side:
                board = [-x for x in board[::-1]]
            masks = [1 << -x if x < 0 else 0 for x in board]
            if forced_lines(v.board, masks, v.quiet, 4)[0]:
                counts["revealed"] += 1
        memory.push(event)
        referee.step(tuple(event[1:3]))
    winner = game["result"][0]
    row = dict(game=game["game"], counts=counts, score=0.5 if winner == 2 else int(winner == side))
    if first:
        v, info = first
        own = [-x for x in initial[::-1]] if side else initial
        result = continuation(own, v, info["moves"][1], actor, opponent)
        if info["depth"] and (result["score"] != 1 or result["length"] >= 2 * info["depth"]):
            raise ValueError("historical proof did not convert")
        row.update(change=info, result=result)
    return row


def archive(candidate, base, opponent, folders, switch="attack"):
    new, old = load_pair(candidate, base, switch)
    _, other = load_pair(base, opponent, "pooled")
    seen = set()
    for folder in folders:
        meta = json.loads((folder / "evaluation.json").read_text())
        if any(Path(meta[k]).resolve() != p.resolve() for k, p in (("a", base), ("b", opponent))):
            raise ValueError("wrong historical match")
        games = read_run(folder, "b")[0]
        for game in games:
            if game["game"] % 2:
                opening = tuple(game["initial"])
                if opening in seen:
                    raise ValueError("duplicated historical opening")
                seen.add(opening)
            yield dict(folder=str(folder), **retrospective(new, old, other, game))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("candidate", "base", "opponent"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("folders", type=Path, nargs="+")
    p.add_argument("--switch", choices=("attack", "follow"), default="attack")
    args = p.parse_args()
    torch.set_num_threads(1)
    for rec in archive(args.candidate, args.base, args.opponent, args.folders, args.switch):
        print(json.dumps(rec), flush=True)
