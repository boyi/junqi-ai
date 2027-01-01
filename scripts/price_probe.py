"""Aggregate, read-only transfer check on volunteered 114 games. No records are written."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import torch

from junqi import challenge140
from junqi.challenge119 import reverse
from junqi.envs.game import Memory
from junqi.models import price as model
from junqi.search import column, price
from scripts.paired_reserve_replies import volunteered


def counterfactual(d, m, advanced, net, base):
    """Measure gate coverage only. Do not turn a hypothesized rank into policy evidence."""
    v = d.v
    i, j = m
    if (
        9 in v.board
        or v.quiet >= 60
        or column.mobile(v.board, 0) < 4
        or v.board[i] < 4
        or v.board[j]
        or len(v.actions) < 2
    ):
        return set()
    other = max(
        (
            r
            for k, r in enumerate(v.board)
            if k != i and k not in column.BASES and 1 <= r <= 10
        ),
        default=0,
    )
    if other >= v.board[i]:
        return set()
    ranks = d.guard.known
    f = v.board.index(12)
    mine = v.board[f - 5] == 11 and all(v.board[u] in (10, 11) for u in (f - 1, f + 1))
    if mine and not any(1 in ids and k not in column.BASES for k, ids in ranks.items()):
        return set()
    counts = set()
    for k in advanced:
        candidates = [r for r in ranks[k] if 4 <= r <= min(9, v.board[i]) and r > other]
        if not candidates:
            continue
        counts.add("relaxed")
        if min(ranks[k]) >= 4 and max(ranks[k]) <= 9:
            counts.add("allow_earlier")
        if v.history[-1][2] == k and v.history[-1][0] == 1:
            counts.add("allow_uncertain")
        if d.guard.forced or d.guard.danger or d.guard.probes:
            continue
        # A compatible bomb or engineer could take other actions. Never call
        # this conditional race a forced loss in the actual game.
        q = column.Threat(k, max(candidates), mine)
        depth = next((n for n in (5, 4, 3) if column.race(d, q, [m], n, False)), 0)
        if not depth:
            continue
        counts.add("conditional_route")
        # The race solver only covers ordinary officers. If a rail-turning
        # engineer remains possible, do not claim coverage of all lower ranks.
        if 1 in ranks[k]:
            counts.add("engineer_possible")
            continue
        pool = [
            a
            for a in v.actions
            if not v.board[a[1]] and a != m and a in d.guard.allowed
        ]
        safe = column.race(d, q, pool, depth, True)
        if not safe:
            continue
        counts.add("conditional_cover")
        verified = column.pursuit.screen(v, m, safe)
        if not verified:
            continue
        counts.add("conditional_offer")
        if net is not None:
            proposal = column.pick(base.actor, v, verified)
            scores = price.predict(net, base, v, m, proposal)
            for mode in price.MODES:
                if price.choose(scores, mode):
                    counts.add("conditional_" + mode)
    return counts


def diagnose(v, m, net=None, base=None):
    """Overlapping reasons why a possible officer near our flag may not trigger."""
    d = column.Defence(v)
    tags = set()
    for depth in (1, 2, 3):
        if d.check([m], depth, False):
            tags.add(f"loss_within_{depth}")
            if d.check(v.actions, depth, True):
                tags.add("alternative_holds")
            break
    ranks = d.guard.known
    advanced = {
        i
        for i, ids in ranks.items()
        if i >= 25
        and i not in column.BASES
        and v.moved[i]
        and any(4 <= r <= 9 for r in ids)
    }
    if not advanced:
        return tags
    tags.add("possible")
    tags.update(counterfactual(d, m, advanced, net, base))
    if any(i >= 45 for i in advanced):
        tags.add("rear")
    certain = {i for i in advanced if min(ranks[i]) >= 4 and max(ranks[i]) <= 9}
    if not certain:
        tags.add("ambiguous_only")
    elif v.history[-1][2] not in certain or v.history[-1][0] != 1:
        tags.add("other_piece_last")
    else:
        tags.add("officer_last")
    if 9 in v.board:
        tags.add("commander")
    if column.mobile(v.board, 0) < 4:
        tags.add("few_movers")
    if v.board[m[1]]:
        tags.add("combat")
    if v.board[m[0]] < 4:
        tags.add("low_rank")
    return tags


@torch.no_grad()
def evaluate(net, base, own, first, h, *, diagnostics=False):
    a = Memory(own, 0, first)
    b = Memory(own[::-1], 1, first ^ 1)
    counts = Counter()
    predictions = defaultdict(list)
    for t, e in enumerate(h):
        if not e[0]:
            counts["ai_moves"] += 1
            v = a.decision()
            if b.decision() != v:
                raise ValueError("seat mismatch")
            m = tuple(e[1:3])
            if diagnostics:
                tags = diagnose(v, m, net, base)
                counts.update(tags)
                if len(h) - t <= 6:
                    counts["last_turns"] += 1
                    counts.update("last_" + key for key in tags)
            if not e[3] and t >= 8:
                x = price.features(v, m)
                y = net.estimate(
                    net.standard(torch.tensor([x], dtype=torch.float32))
                ).item()
                predictions["early" if t < 40 else "late"].append(y)
            if column.target(v, m):
                counts["target"] += 1
                q = column.inspect(v, m)
                if q and q.moves:
                    counts["offers"] += 1
                    candidate = column.pick(base.actor, v, q.moves)
                    scores = price.predict(net, base, v, m, candidate)
                    for mode in price.MODES:
                        counts[mode] += price.choose(scores, mode)
        a.push(e)
        b.push(reverse(e))
    return counts, predictions


def run(weights, folder):
    torch.set_num_threads(1)
    net = model.load(json.loads(weights.read_text()))
    base = challenge140.load()[1].player
    totals = Counter()
    scores = Counter()
    defeats = Counter()
    errors = defaultdict(list)
    baseline = defaultdict(list)
    for own, first, h, y in volunteered(folder, scored=True):
        counts, predictions = evaluate(net, base, own, first, h, diagnostics=True)
        if y == 0:
            defeats.update({k: n for k, n in counts.items() if k.startswith("last_")})
        totals.update(counts)
        scores[y] += 1
        for phase, values in predictions.items():
            # Average within each game first. Moves are not independent trials.
            errors[phase].append(sum((p - y) ** 2 for p in values) / len(values))
            baseline[phase].append((0.5 - y) ** 2)
            totals[phase] += len(values)
    print("actual 114", [scores[k] for k in (1, 0.5, 0)])
    print("coverage", dict(sorted(totals.items())))
    print("final six plies in actual losses", dict(sorted(defeats.items())))
    for phase, values in errors.items():
        print(
            phase,
            "games",
            len(values),
            "MSE",
            round(sum(values) / len(values), 5),
            "constant",
            round(sum(baseline[phase]) / len(values), 5),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("weights", type=Path)
    p.add_argument("folder", type=Path)
    run(**vars(p.parse_args()))
