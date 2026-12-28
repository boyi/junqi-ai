"""Check recorded decisions and the repaired policy on identical public prefixes."""

import argparse
import json
from collections import Counter
from pathlib import Path
from random import Random

import torch

from junqi.agents.inference import probabilities
from junqi.audit_tactics import inspect_deep
from junqi.envs.game import replay, rotate
from junqi.models.policy import encode, load_actor
from junqi.search.evidence import ORIGINS, Evidence
from junqi.search.safety import choices
from junqi.search.sampling import Sampler, opening
from junqi.search.tree import Simulation
from junqi.training.branches import decision
from junqi.training.storage import records
from scripts.safe_pairs import Original
from scripts.safe_play import restore


def alternate(v, rng):
    sampler = Sampler(Evidence(v.history), [[1.0] * 12 for _ in ORIGINS])
    own = opening(v)[30:]
    for _ in range(12):
        ranks = sampler.draw(rng)
        board = [-ranks.get(i, 0) for i in range(30)] + own
        try:
            s = Simulation(board, v.history)
        except ValueError:
            continue
        if not s.game.is_terminal():
            yield board, s.decision()


def invariant(actor, v, rng):
    dist = probabilities(actor, v)
    boards = set()
    for board, other in alternate(v, rng):
        if other != v or probabilities(actor, other) != dist:
            raise ValueError("private information changed decision")
        boards.add(tuple(board))
        if len(boards) == 2:
            return dist
    raise ValueError("fewer than two compatible layouts")


def audit_search(model, folders):
    """Replay frozen search games using a fresh single-position inference call."""
    torch.set_num_threads(1)
    actor = load_actor(model)
    rng = Random(442)
    summary = {}
    for folder in folders:
        stats = Counter()
        examples = []
        for path in sorted(folder.glob("*.jsonl")):
            for r in records(path):
                replay(r)
                side = r["players"].index("new")
                times = [p for p, m in enumerate(r["events"]) if m[0] == side]
                ply = times[len(times) // 2]
                v = decision(r, ply)
                dist = invariant(actor, v, rng)
                move = v.actions[dist.index(max(dist))]
                if move != rotate(r["events"][ply][1:3], side):
                    raise ValueError("single inference differs from recorded move")
                if move not in choices(v):
                    raise ValueError("cached guard differs from uncached audit")
                stats["invariant"] += 1
                stats["red" if not side else "black"] += 1
                for t, event in enumerate(r["events"]):
                    if event[0] == side:
                        continue
                    old = rotate(event[1:3], 1 - side)
                    state = decision(r, t)
                    allowed = choices(state)
                    if old in allowed:
                        continue
                    stats["reconsidered"] += 1
                    weights = probabilities(actor, state)
                    changed = state.actions[weights.index(max(weights))]
                    if changed not in allowed:
                        raise ValueError("failed correction")
                    if len(examples) < 5:
                        examples.append([path.name, r["game"], t + 1, old, changed])
        if not stats["invariant"]:
            raise ValueError("no search records")
        summary[folder.name] = dict(**stats, examples=examples)
    print(json.dumps(summary, indent=2))


@torch.no_grad()
def check(model, folder):
    torch.set_num_threads(1)
    actor = restore(model)
    original = Original(torch.load(model, map_location="cpu", weights_only=True))
    old, new = Counter(), Counter()
    keys = (
        "missed_certain_flag",
        "missed_terminal_win",
        "missed_certain_defence",
        "missed_forced_flag_next",
        "avoidable_last_loss",
        "avoidable_flag_in_two",
        "losing_attack",
        "quiet_hanging_piece",
        "bomb_on_small_piece",
    )
    examples = {}
    rng = Random(435)
    verified = 0
    for path in sorted(folder.glob("*-learned.jsonl"))[:16]:
        for r in records(path):
            replay(r)
            side = r["players"].index("learned")
            times = [p for p, m in enumerate(r["events"]) if m[0] == side]
            views = [decision(r, p) for p in times]
            priors = actor(encode(views, informed=True)).softmax(1)
            for i, (ply, v) in enumerate(zip(times, views, strict=True)):
                p = priors[i, : len(v.actions)].tolist()
                a = rotate(tuple(r["events"][ply][1:3]), side)
                before = original.refine(actor, v, p)
                if v.actions[before.index(max(before))] != a:
                    raise ValueError("034 action mismatch")
                after = actor.search.refine(actor, v, p)
                b = v.actions[after.index(max(after))]
                one = inspect_deep(v, a)
                two = inspect_deep(v, b) if a != b else one
                old.update(one)
                new.update(two)
                for key in keys:
                    if one[key] and not two[key]:
                        examples.setdefault(key, [path.name, r["game"], ply + 1, a, b])
                if i == len(times) // 2:
                    invariant(actor, v, rng)
                    verified += 1
    if not verified or not examples:
        raise ValueError("no checks performed")
    print(json.dumps(dict(invariant=verified, old=old, new=new, examples=examples), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--search", action="store_true")
    args = parser.parse_args()
    if args.search:
        audit_search(args.model, args.folders)
    elif len(args.folders) == 1:
        check(args.model, args.folders[0])
    else:
        parser.error("expected one 034 record directory")
