"""Belief-aware tactical policy. No access to the referee or future events."""

from functools import lru_cache

from junqi.agents.baselines import threats
from junqi.models.belief import possibilities
from junqi.models.tactics import INITIAL, features

# These are initial logit weights, optimized together with the network.
PRIOR = dict(
    INITIAL,
    defend=4.0,
    guard=1.8,
    attack=1.0,
    mine_risk=-1.3,
    remove=1.8,
    survive=1.2,
    safe_defence=5.0,
    intercept=2.0,
    break_loop=-3.0,
)
COUNTS = (0, 3, 3, 3, 2, 2, 2, 2, 1, 1, 2, 3, 1)


@lru_cache(4096)
def exchange(rank, candidates):
    """Estimate removal and survival by initial multiplicity, not a posterior.

    Only the endpoints zero and one imply a logically certain outcome.
    """
    total = remove = survive = 0
    for enemy in candidates:
        weight = COUNTS[enemy]
        total += weight
        if enemy == 12 or (rank == 1 and enemy == 11):
            survive += weight
        elif rank == 10 or enemy == 10 or rank == enemy:
            remove += weight
        elif rank > enemy:
            survive += weight
    return (remove + survive) / total, survive / total


def assess(v, *, known=None):
    """Return trainable features and a nonempty subset of the legal actions."""
    if known is None:
        known = possibilities(v.history)
    board = v.board
    targets = [j for j in (1, 3) if board[j] == -12 or 12 in known.get(j, ())]
    if -12 in board:
        targets = [board.index(-12)]
    danger = threats(v)
    rows = features(v, targets)
    wins, saves, attempts, probes, viable, fresh, draws = [], [], [], [], [], [], []
    # Include the entire quiet interval so a longer circuit cannot reset memory.
    recent = [
        event[1:3] for event in v.history[-max(8, v.quiet) :] if not event[0] and event[3] == 0
    ]
    for k, (i, j) in enumerate(v.actions):
        remove = survive = 0.0
        attack = board[j] < 0
        if attack:
            options = (12,) if board[j] == -12 else tuple(known[j])
            remove, survive = exchange(board[i], options)
            if options == (12,):
                wins.append(k)
            elif 12 in options:
                probes.append(k)
            if j in danger and remove:
                attempts.append(k)
                if remove == 1:
                    saves.append(k)
        elif v.quiet == 69:
            draws.append(k)
        repeated = not attack and recent.count((i, j)) >= 2
        if not attack or remove:
            viable.append(k)
            if not repeated:
                fresh.append(k)
        rows[k].extend(
            (
                remove,
                survive,
                remove if j in danger else 0,
                remove if j >= 30 and v.moved[j] else 0,
                repeated,
            )
        )

    # A certain capture wins even if our own flag is under attack. A single
    # move cannot clear two threats. In that case try the HQ or take a draw.
    allowed = wins
    if not allowed and danger:
        if len(danger) == 1:
            allowed = saves or (attempts + probes)
        allowed = allowed or draws or probes
    allowed = set(allowed or fresh or viable or range(len(v.actions)))
    return rows, [k in allowed for k in range(len(v.actions))]
