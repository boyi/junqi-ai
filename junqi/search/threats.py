"""Check counterplay from masked observations before allowing a tactical override."""

from copy import copy

import torch

from junqi.models.contrast import worlds
from junqi.search.commitment import MIN_GAIN
from junqi.search.pursuit import continue_games
from junqi.search.rescue import Defence
from junqi.search.tree import Simulation, estimates


def remote(view):
    """In the defender's frame the other army's last three rows are 0..14."""
    from junqi.models.recapture import groups

    other, contact = groups(view)
    return not contact and any(
        target < 15 and view.board[target] < 0
        for _, target in (view.actions[i] for i in other)
    )


def frozen(actor):
    """Use 061 search without recursively invoking the candidate being tested."""
    ref = copy(actor)
    search = ref.search = copy(actor.search)
    search.threats = None
    search.breadth = search.recapture = None
    search.contrast = search.entry_replies = None
    return ref


@torch.no_grad()
def confirm(actor, v, moves):
    from junqi.agents.inference import probabilities
    from junqi.models.recapture import combine, simulate

    ref = frozen(actor)
    count = 0

    def check(plans):
        nonlocal count
        for u in plans:
            if actor.search.threats == "remote" and not remote(u):
                continue
            scores = probabilities(ref, u)
            plans[u] = ([u.actions[scores.index(max(scores))]], {})
            count += 1

    data = simulate(actor, v, moves, "paired063", refine=check)
    x = combine(*data, "average")
    return actor.search.contrast(x[None])[0].item(), count


def sacrifices(v, original):
    if v.board[original[1]] or len(v.actions) < 2:
        return []
    proof = Defence(v)
    if original not in proof.guard.hangs:
        return []
    pool = set(v.actions)
    for depth in (1, 2, 3):
        pool = proof.check(sorted(pool), depth, True)
        pool -= proof.check(sorted(pool), depth, False)
        if original not in pool or len(pool) < 2:
            return []
    if not pool <= proof.guard.hangs:
        return []
    return [original, *sorted(pool - {original})]


def select(values):
    """Compare each candidate against the same reference on each sample."""
    delta = (values - values[..., :1]).mean(dim=(0, 2))
    lower = delta.amin(dim=0)
    idx = lower.argmax().item()
    return (idx if lower[idx].item() > MIN_GAIN else 0), delta


@torch.no_grad()
def defence(actor, v, original, *, tag="paired063"):
    moves = sacrifices(v, original)
    if not moves:
        return None
    sims = []
    try:
        for _, b in worlds(actor.search, v, tag=tag):
            for move in moves:
                s = Simulation(b, v.history)
                if s.decision() != v:
                    raise ValueError("changed defensive observation")
                s.move(move)
                sims.append(s)
    except ArithmeticError:
        return None
    readings = []
    for ply in range(2, 9):
        continue_games(actor.search.replies if ply <= 3 else actor, sims)
        if ply in (4, 8):
            readings.append(list(estimates(actor.search, sims)))
    from junqi.models.contrast import SAMPLES

    values = torch.tensor(readings).reshape(2, 2, SAMPLES, len(moves))
    idx, delta = select(values)
    return {"moves": moves, "index": idx, "delta": delta.tolist()}


def reconsider(actor, v, scores):
    original = v.actions[scores.index(max(scores))]
    report = defence(actor, v, original)
    if report is None or not report["index"]:
        return scores
    selected = report["moves"][report["index"]]
    return [float(m == selected) for m in v.actions]
