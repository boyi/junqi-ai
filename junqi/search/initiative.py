"""Compare a fixed two-turn flag raid to the value of keeping a defence."""

from copy import copy
from dataclasses import dataclass

import torch

from junqi._engine import opportunities
from junqi.models.contrast import worlds
from junqi.search.attack import prove
from junqi.search.blockade import analyze
from junqi.search.endgame import terminal_moves
from junqi.search.evidence import Evidence, combat
from junqi.search.guard import entrances
from junqi.search.habits import forecast
from junqi.search.joint import MINES
from junqi.search.pursuit import continue_games
from junqi.search.refuge import failures
from junqi.search.rescue import Defence
from junqi.search.tree import Simulation, estimates

DRAWS = 16
TAGS = ("entry074", "entry074-check")


def targets(v):
    if v.quiet >= 67 or len(v.actions) < 2 or len({i for i, _ in v.actions}) != 2:
        return []
    return [
        (i, j)
        for i, j in v.actions
        if j in (0, 2, 4, 6, 8) and v.board[j] < 0 and v.board[i] != 10
    ]


def candidates(v, original, fallback):
    """Only contest a deduced flag, never pick a different HQ per draw."""
    options = [m for m in targets(v) if m != fallback]
    if not options or fallback[1] in (1, 3):
        return None
    proof = Defence(v)
    g = proof.guard
    if g.danger or g.forced or g.probes:
        return None
    flags = [f for f in (1, 3) if g.known.get(f) == {12}]
    if len(flags) != 1:
        return None
    flag = flags[0]
    options = [
        (i, j)
        for i, j in options
        if j in entrances(flag)
        and (i, j) in g.allowed
        and any(combat(v.board[i], r) == 1 for r in g.known[j])
    ]
    if not options:
        return None
    wins, lost, _ = terminal_moves(v, g)
    if wins or prove(v, g.known)[1] or analyze(v, fallback).can_win:
        return None
    # New speculative attacks must hold against even the widened rank sets
    # for one turn. A return to the 061 proposal is tested on both paired
    # batches below, like all candidates.
    secure = proof.check(options, 1, True)
    options = [m for m in options if m not in lost and (m == original or m in secure)]
    for depth in (1, 2, 3):
        if not options:
            return None
        failed = proof.check(options, depth, False)
        options = [m for m in options if m not in failed]
    return (flag, [fallback, *options]) if options else None


@dataclass(frozen=True)
class Trial:
    # Counts of forced wins at the same flag in each group of 16.
    wins: tuple
    losses: tuple
    safe: tuple


def materialize(v, armies, flag):
    positions = []
    masks = []
    cells = Evidence(v.history).at
    for board in armies:
        y = list(v.board)
        for cell, token in cells.items():
            y[cell] = board[token]
        if y[flag] != -12:
            raise ValueError("sample contradicts deduced flag")
        positions.append(y)
        masks.append([1 << -x if x < 0 else 0 for x in y])
    return positions, masks


def assess(v, armies, moves, flag):
    if len(armies) != 2 * DRAWS or flag not in (1, 3):
        raise ValueError("expected two complete groups and one headquarters")
    positions, masks = materialize(v, armies, flag)
    immediate = failures(v, moves, masks, 1)
    losses = failures(v, moves, masks, 2)
    wins = []
    for start in (0, DRAWS):
        data = opportunities(positions[start : start + DRAWS], v.quiet, moves)
        wins.append(tuple(row[0] + row[3 if flag == 1 else 4] for row in data))
    return Trial(
        tuple(wins),
        tuple(map(len, losses)),
        tuple(r <= immediate[0] for r in immediate),
    )


def shortlist(trial):
    """Freeze one challenger before seeing the independent confirmation."""
    ranked = []
    for i, ok in enumerate(trial.safe[1:], 1):
        gains = [row[i] - row[0] for row in trial.wins]
        if ok and min(gains) >= 2:
            ranked.append((min(gains), sum(gains), -trial.losses[i], -i))
    return -max(ranked)[-1] if ranked else None


def advance(policy, sims, flag):
    """The attacker can always take the deduced flag. Other play is masked."""
    other = []
    for sim in sims:
        if sim.game.is_terminal():
            continue
        v = sim.decision()
        if sim.game.current_player() == 0:
            take = next((m for m in v.actions if m[1] == flag), None)
            if take is not None:
                sim.move(take)
                continue
        other.append(sim)
    continue_games(policy, other)


@torch.no_grad()
def continuation(actor, v, armies, moves, flag):
    """Both moves per draw, both seats use their own observation."""
    sims = []
    for board in armies:
        for m in moves:
            sim = Simulation(board, v.history)
            if sim.decision() != v:
                raise ValueError("sample changed the observation")
            sim.move(m)
            sims.append(sim)
    values = []
    for ply in range(2, 13):
        advance(actor.search.replies if ply <= 3 else actor, sims, flag)
        if ply in (4, 12):
            scores = list(estimates(actor.search, sims))
            values.append(tuple(zip(scores[::2], scores[1::2], strict=True)))
    return tuple(values)


def accept(mode, wins, values):
    """Each draw group must independently prefer the raid at both horizons."""
    for horizon in values:
        for group in range(2):
            pairs = horizon[group * DRAWS : (group + 1) * DRAWS]
            if len(pairs) != DRAWS:
                raise ValueError("incomplete rollout")
            retained = sum(old for old, _ in pairs)
            attack = sum(new for _, new in pairs)
            if mode == "floor":
                attack = min(attack, wins[group])
            if attack <= retained + 0.5:
                return False
    return True


def draw(search, v, tag):
    samples = list(worlds(search, v, tag=tag, count=DRAWS))
    if [i for i, _ in samples] != [0] * DRAWS + [1] * DRAWS:
        raise ValueError("unexpected sample groups")
    return [b for _, b in samples]


def weighted_delta(pairs, mines, chance):
    """Reweight paired outcomes, never select a different action per stratum."""
    if len(pairs) != DRAWS or len(mines) != DRAWS or not 0 <= chance <= 1:
        raise ValueError("invalid paired mine estimate")
    strata = [[], []]
    for (old, new), mined in zip(pairs, mines, strict=True):
        strata[int(mined)].append(new - old)
    # Missing outcomes must not inflate the case for attacking. Use the
    # lowest possible paired gain for any unsupported probability mass.
    plain, mined = (sum(x) / len(x) if x else -1.0 for x in strata)
    return (1 - chance) * plain + chance * mined


@torch.no_grad()
def adjust(search, v, target, fresh, pairs):
    evidence = Evidence(v.history)
    token = evidence.at[target]
    prob = 0.0
    if token < 10:
        distribution = forecast(search.formation, v, evidence, search.habit)
        prob = float(distribution[MINES[:, token].bool()].sum().clamp(0, 1))
    mined = [b[token] == -11 for b in fresh]
    scores = [
        weighted_delta(pairs[i : i + DRAWS], mined[i : i + DRAWS], prob)
        for i in (0, DRAWS)
    ]
    return prob, scores


def supported(v, fresh, moves, flag, chance):
    """Reprice short wins too. Never switch actions after seeing a stratum."""
    positions, masks = materialize(v, fresh, flag)
    old, new = failures(v, moves, masks, 2)
    target = moves[1][1]
    for start in (0, DRAWS):
        gain = 0.0
        for mine, weight in ((True, chance), (False, 1 - chance)):
            group = [
                k
                for k in range(start, start + DRAWS)
                if (positions[k][target] == -11) == mine
            ]
            if not group:
                gain -= weight
                continue
            data = opportunities([positions[k] for k in group], v.quiet, moves)
            before, after = [row[0] + row[3 if flag == 1 else 4] for row in data]
            if not after and (new - old).intersection(group):
                return False
            gain += weight * ((after - before) / len(group))
        if gain < 2 / DRAWS:
            return False
    return True


def report(search, actor, v, original, fallback):
    options = candidates(v, original, fallback)
    if not options:
        return None
    flag, actions = options
    try:
        first = assess(v, draw(search, v, TAGS[0]), actions, flag)
        index = shortlist(first)
        if index is None:
            return None
        moves = [fallback, actions[index]]
        fresh = draw(search, v, TAGS[1])
        check = assess(v, fresh, moves, flag)
    except ArithmeticError:
        return None
    if shortlist(check) != 1:
        return None
    values = continuation(actor, v, fresh, moves, flag)
    wins = [row[1] for row in check.wins]
    prob, adjusted = adjust(search, v, moves[1][1], fresh, values[-1])
    if search.refuge == "floor":
        use = accept("floor", wins, values)
    else:
        use = accept("late", wins, values[-1:])
        if search.refuge in ("initiative", "calibrated"):
            use = use and min(adjusted) > 0.5 / DRAWS
    if search.refuge == "calibrated" and use:
        use = supported(v, fresh, moves, flag, prob)
    return {
        "moves": moves,
        "flag": flag,
        "actions": actions,
        "index": index,
        "first": first,
        "check": check,
        "values": values,
        "mine": prob,
        "adjusted": adjusted,
        "use": use,
    }


def reconsider(search, actor, v, result, prior):
    from junqi.search.refuge import reconsider as retreat

    control = copy(search)
    control.refuge = "tie"
    saved = retreat(control, v, result, prior, actor=actor)
    original = v.actions[result.index(max(result))]
    fallback = v.actions[saved.index(max(saved))]
    choice = report(search, actor, v, original, fallback)
    if not choice or not choice["use"]:
        return saved
    return [float(m == choice["moves"][1]) for m in v.actions]
