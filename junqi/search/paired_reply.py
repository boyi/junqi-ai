"""Compare two actions on identical posterior draws using each player's own view."""

from dataclasses import dataclass

import torch

from junqi.agents.baselines import threats
from junqi.envs.game import CAMPS
from junqi.search.camp_reply import event_key
from junqi.search.guard import entrances
from junqi.search.intent import baseline
from junqi.search.matched import armies
from junqi.search.tree import Simulation

SAMPLE_SEED = 88117
COUNT = 4
DEPTH = 4
FEATURES = (
    "start_in_camp",
    "start_near_flag",
    "move_officer",
    "move_engineer",
    "occupy_camp",
    "target_left",
    "attacked",
    "reply_near_flag",
    "threat_after_reply",
    "can_race",
    "probe_possible",
    "follow_other",
    "probe",
    "officer_attacks",
    "win_contact",
    "lose_contact",
    "take_target",
    "threat_after_counter",
    "pressure",
    "probe_left",
    "kill",
    "casualty",
    "lost_officer",
    "lost_engineer",
    "capture_in_reply",
    "end",
    "points",
)


@dataclass(frozen=True)
class Route:
    # Events are a trace for the audit only. No identities from a sampled board.
    trace: tuple[tuple[int, ...], ...]
    features: tuple[float, ...]


@dataclass(frozen=True)
class Pair:
    left: Route
    right: Route


def check(v):
    if any(r < 0 and r not in (-12, -13) for r in v.board):
        raise ValueError("unmasked observation")


def outlook(u, j):
    if u is None:
        return False, False, False
    flags = (u.board.index(-12),) if -12 in u.board else (1, 3)
    pressure = any(y in flags and u.board[y] < 0 for _, y in u.actions)
    access = (
        u.board[j] == -13
        and not u.moved[j]
        and any(y == j and u.board[i] == 1 for i, y in u.actions)
    )
    return bool(threats(u)), pressure, access


def route(search, actor, v, board, m, other, j, cache):
    sim = Simulation(board, v.history)
    if sim.decision() != v or sim.game.current_player() != 0:
        raise ValueError("incompatible private observation")
    sim.move(m)
    own = {}
    for ply in range(1, DEPTH):
        if sim.game.is_terminal():
            break
        if sim.game.current_player() != ply % 2:
            raise ValueError("wrong player")
        u = sim.decision()
        check(u)
        if ply % 2 == 0:
            own[ply] = u
        if u not in cache:
            cache[u] = baseline(search, actor, u)
        sim.move(cache[u])
    terminal = sim.game.is_terminal()
    if not terminal:
        own[4] = sim.decision()
        check(own[4])
    seq = sim.prefix
    flag = entrances(v.board.index(12))
    response = seq[1] if len(seq) > 1 else None
    follow = seq[2] if len(seq) > 2 else None
    danger, attack, access = outlook(own.get(2), j)
    late, pressure, probe = outlook(own.get(4), j)
    losses = []
    kills = 0
    for side, _, _, result, rank, _, _ in sim.history[len(v.history) :]:
        if result == 3 or result == (1 if side else 2):
            losses.append(rank)
        if result == 3 or result == (2 if side else 1):
            kills += 1
    # Only the simulated public history and the root player's own ranks enter this vector.
    values = (
        m[1] in CAMPS,
        m[1] in (0, 2, 4, 6, 8),
        7 <= v.board[m[0]] <= 9,
        v.board[m[0]] == 1,
        bool(response and response[2] in CAMPS),
        bool(response and response[1] == j),
        bool(response and response[3]),
        bool(response and response[2] in flag),
        danger,
        attack,
        access,
        bool(follow and follow[1:3] == other),
        bool(follow and access and follow[2] == j and own[2].board[follow[1]] == 1),
        bool(follow and follow[3] and 7 <= own[2].board[follow[1]] <= 9),
        bool(follow and follow[3] == 1),
        bool(follow and follow[3] in (2, 3)),
        bool(follow and follow[2] == j and follow[3] in (1, 3)),
        late,
        pressure,
        probe,
        kills,
        len(losses),
        any(7 <= x <= 9 for x in losses),
        1 in losses,
        bool(len(seq) > 3 and seq[3][3] in (1, 3)),
        terminal,
        sim.game.get_rewards()[0] if terminal else 0,
    )
    if len(values) != len(FEATURES):
        raise ValueError("invalid feature count")
    return Route(tuple(event_key(e) for e in seq), tuple(map(float, values)))


@torch.no_grad()
def compare(search, actor, v, left, right, j):
    check(v)
    if (
        left == right
        or left not in v.actions
        or right not in v.actions
        or v.board[left[1]]
        or v.board[right[1]]
        or j not in range(10)
        or v.board[j] != -13
        or v.moved[j]
    ):
        raise ValueError("expected two quiet alternatives and a concealed target")
    cache = {}
    result = []
    for b in armies(search, v, seed=SAMPLE_SEED, count=COUNT):
        a = route(search, actor, v, b, left, right, j, cache)
        c = route(search, actor, v, b, right, left, j, cache)
        result.append(Pair(a, c))
    return tuple(result)
