"""Trainable linear logit prior. Every feature is public or the player's own."""

from junqi.agents.baselines import threats
from junqi.envs.game import CAMPS

# Coefficients are initial parameters. PPO updates them with the MLP.
INITIAL = dict(
    flag=18.0,
    defend=10.0,
    hq=7.0,
    progress=1.6,
    advance=1.1,
    camp=0.45,
    reverse=-4.0,
    repeat=-2.0,
    attack=0.6,
    force=2.4,
    breach=2.2,
    mine_risk=-2.0,
    engineer=1.8,
    guard=1.0,
    retreat=-1.0,
)


def features(v, targets=None):
    b = v.board
    danger = threats(v)
    if targets is None:
        targets = [b.index(-12)] if -12 in b else [1, 3]
    recent = [(e[1], e[2]) for e in v.history[-12:] if e[0] == 0]
    distances = [min(i // 5 + abs(i % 5 - j) for j in targets) for i in range(60)]
    result = []
    for i, j in v.actions:
        rank, attack = b[i], b[j] < 0
        mine = attack and j < 10 and not v.moved[j]
        # A high officer can press forward. A possible mine near HQ favours
        # the engineer. No combat result or enemy rank is queried here.
        strength = rank / 9 if rank < 10 else 0.35
        row = dict(
            flag=b[j] == -12,
            defend=j in danger,
            hq=j in targets and attack,
            progress=(distances[i] - distances[j]) / 3,
            advance=(11 - j // 5) / 11,
            camp=j in CAMPS,
            reverse=bool(recent and recent[-1] == (j, i)),
            repeat=(i, j) in recent,
            attack=attack,
            force=strength * (1 if attack else 0.45),
            breach=distances[j] == 1,
            mine_risk=mine and rank != 1,
            engineer=mine and rank == 1,
            guard=attack and j >= 35,
            retreat=distances[j] > distances[i],
        )
        result.append([row[k] for k in INITIAL])
    return result
