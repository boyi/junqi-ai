"""Infer flag position by rescoring observed replies in paired, sampled worlds."""

from math import log

import torch

from junqi.envs.game import Memory, private_setup, rotate
from junqi.models import headquarters as hq
from junqi.models.policy import encode
from junqi.search.paired_reply import check
from scripts.flag_location_rows import swap
from scripts.route_variants import draws, public


def hypotheses(v, samples):
    """For each sampled army, change only the two immobile HQ occupants."""
    check(v)
    if any(v.board[h] != -13 for h in hq.HQ) or samples < 1:
        raise ValueError("expected two unknown headquarters and positive sample count")
    events = public(v)
    if not events:
        raise ValueError("missing defender turns")
    first = events[0][0]
    for army in draws(v, samples, 18701):
        left = army if army[1] == -12 else swap(army)
        memories = [Memory(private_setup(b, 1), 1, first) for b in (left, swap(left))]
        for t, e in enumerate(events):
            if e[0] and t >= len(events) - 16:
                a, b = (mem.decision() for mem in memories)
                if a.actions != b.actions:
                    raise ValueError("immobile flag changed legal actions")
                yield a, b, a.actions.index(rotate(e[1:3], 1))
            for mem in memories:
                mem.push(e)


@torch.no_grad()
def inverse(actor, v, samples=4):
    """Average signed left-minus-right evidence over samples, never actual ranks."""
    pairs = list(hypotheses(v, samples))
    if not pairs:
        raise ValueError("missing defender turns")
    batch = encode([w for a, b, _ in pairs for w in (a, b)], informed=True)
    logits = actor(batch)
    probs = logits.softmax(1).tolist()
    moves = logits.argmax(1).tolist()
    totals = [0.0] * 6
    for k, (a, _, m) in enumerate(pairs):
        i = 2 * k
        # Mix in a legal random move so a mask in the proxy policy never
        # assigns zero probability to a move made by a different defender.
        eps = 0.05 / len(a.actions)
        x, y = (0.95 * probs[j][m] + eps for j in (i, i + 1))
        score = log(x / y)
        top = int(moves[i] == m) - int(moves[i + 1] == m)
        valid = int(batch.mask[i, m]) - int(batch.mask[i + 1, m])
        last = len(a.history) == len(v.history) - 1
        for j, diff in enumerate((score, top, valid)):
            totals[j] += diff / samples
            if last:
                totals[j + 3] += diff / samples
    return totals
