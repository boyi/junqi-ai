"""122. Compare a camp transfer with 119 using both players' information sets."""

from copy import copy
from dataclasses import dataclass

import numpy as np
import torch
from junqi._engine import attack_support, moves, relays

from junqi.envs.game import reconstruct, rotate
from junqi.models.choice_belief import distribution
from junqi.models.policy import encode
from junqi.search.blockade import analyze
from junqi.search.engineer_entry import estimates
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard, after, entrances
from junqi.search.matched import complete
from junqi.search.paired_reply import check
from junqi.search.rescue import Defence
from junqi.search.safety import choices
from junqi.search.sampling import Sampler
from junqi.search.tempo import advance
from junqi.search.tree import Simulation
from scripts.formation_rescue import Watch, continue_watch, rescue


def rush(v):
    """A commander rushes a revealed flag, without seeing enemy ranks."""
    if -12 not in v.board or 9 not in v.board:
        return set()
    x = v.board.index(9)
    if x >= 30:
        return set()
    gates = entrances(v.board.index(-12))
    frontier = [(list(v.board), x, None)]
    for _ in range(3):
        result = set()
        following = []
        for b, pos, first in frontier:
            for i, j in moves(b, 0):
                if i != pos:
                    continue
                root = first or (i, j)
                if j in gates:
                    result.add(root)
                elif not b[j]:
                    following.append((after(b, i, j), j, root))
        if result:
            return result
        frontier = following
    return set()


def action(v, logits, aggressive):
    """Use the same masked policy for all rollouts sharing an observation."""
    wins = {m for m in v.actions if v.board[m[1]] == -12}
    danger = any(v.board[j] == -13 for j in entrances(v.board.index(12)))
    allowed = wins
    if not allowed and danger:
        allowed = Guard(v, Evidence(v.history)).allowed
    if not allowed and aggressive:
        allowed = rush(v)
    return v.actions[
        max(
            (k for k, m in enumerate(v.actions) if not allowed or m in allowed),
            key=logits.__getitem__,
        )
    ]


def trials(actor, v, boards, old, proposal, aggressive):
    """Compare the whole planned sequence, including cancellation on a new reply."""
    new, watch = proposal
    sims = []
    pending = {}
    for b in boards:
        for m, state in ((old, None), (new, watch)):
            s = Simulation(b, v.history)
            if s.game.is_terminal() or s.decision() != v:
                raise ValueError("incompatible root")
            s.move(m)
            if state:
                pending[s] = state
            sims.append(s)
    for t in range(256):
        if all(s.game.is_terminal() for s in sims):
            break
        if t >= 8:
            advance(actor, sims)
            continue
        groups = {}
        for s in sims:
            if not s.game.is_terminal():
                u = s.decision()
                check(u)
                groups.setdefault(u, []).append(s)
        logits = actor(encode(list(groups), informed=True)).tolist()
        for (u, group), row in zip(groups.items(), logits, strict=True):
            default = action(u, row, aggressive and t % 2 == 0)
            for s in group:
                choice = default
                if (
                    t % 2
                    and (state := pending.pop(s, None))
                    and (turn := continue_watch(u, state))
                ):
                    choice, state = turn
                    if state:
                        pending[s] = state
                s.move(choice)
    if any(not s.game.is_terminal() for s in sims):
        return None
    value = [s.game.get_rewards()[0] for s in sims]
    return np.array(value).reshape(-1, 2) / 2 + 0.5


def tactics(v, ev, boards, pair):
    worlds = {1: [], 3: []}
    veto = 0
    for b in boards:
        current = list(v.board)
        for i, t in ev.at.items():
            current[i] = b[t]
        before, after_move = relays(current, v.quiet, pair)
        veto += int(after_move and not before)
        worlds[b.index(-12)].append(current)
    weaker = False
    for group in worlds.values():
        if group:
            (a, shared), (b, common) = attack_support(v.board, v.quiet, group, pair)
            if shared and (not common or a > b):
                weaker = True
    return veto, weaker


@dataclass(frozen=True)
class Panel:
    gains: tuple[float, float]
    counts: tuple[int, int]
    exposed: bool

    @property
    def gain(self):
        return sum(self.gains)


def accept(panels, flags):
    """Positive worst-response margin in both rank models, no sacrificed HQ."""
    if not panels or len(panels) != 2 or not flags:
        return False
    if any(p.exposed or p.gain <= 0 for p in panels):
        return False
    for i, flag in enumerate((1, 3)):
        if flag in flags and (
            not sum(p.counts[i] for p in panels) or sum(p.gains[i] for p in panels) < 0
        ):
            return False
    # Insist that reversing one matched result cannot erase the entire gain.
    return sum(p.gain for p in panels) > 2


def panel(boards, scores, exposed):
    # Apply the more damaging response separately to each plan. Neither
    # simulated player is told which response did better, or the hidden army.
    pessimistic = np.minimum(*scores)
    delta = pessimistic[:, 1] - pessimistic[:, 0]
    by_flag = [
        [float(d) for b, d in zip(boards, delta, strict=True) if b[f] == -12]
        for f in (1, 3)
    ]
    return Panel(tuple(map(sum, by_flag)), tuple(map(len, by_flag)), exposed)


@torch.no_grad()
def compare(base, v, old, proposal):
    """Hold the observed prefix fixed. No real opposing formation is an input."""
    check(v)
    ev = Evidence(v.history, stable_sampling=True)
    layout = distribution(base.nets, v.history).tolist()
    reports = []
    for k, rows in enumerate(estimates(base.actor.search, v, ev)):
        cond = copy(ev)
        if k:
            # In the stress panel the possible invader is the commander.
            token = ev.at[proposal[1].attacker]
            if 9 not in ev.options[token]:
                return None
            cond.options = {**ev.options, token: {9}}
        try:
            boards = complete(
                v, Sampler(cond, rows.tolist()), layout, seed=1221 + k, count=24
            )
        except ValueError:
            return None
        veto, weaker = tactics(v, ev, boards, [old, proposal[0]])
        scores = [
            trials(base.actor, v, boards, old, proposal, t) for t in (False, True)
        ]
        if any(a is None for a in scores):
            return None
        reports.append(panel(boards, scores, bool(veto or weaker)))
    return tuple(reports)


def select(base, v, old):
    """Keep certified prior defences and winning lines ahead of a new plan."""
    check(v)
    if old not in v.actions:
        raise ValueError("illegal reference action")
    candidate = rescue(v)
    if not candidate or candidate[0] == old or old[1] != candidate[0][1]:
        return None
    move, watch = candidate
    d = Defence(v)
    if d.guard.probes or d.check([old], 3, True) or d.check([move], 3, False):
        return None
    if d.check([old], 2, True) and not d.check([move], 2, True):
        return None
    if move not in choices(v, guard=d.guard) or analyze(v, old).can_win:
        return None
    flags = {i for i in (1, 3) if 12 in d.guard.known.get(i, ())}
    try:
        reports = compare(base, v, old, candidate)
    except (ArithmeticError, np.linalg.LinAlgError):
        return None
    if accept(reports, flags):
        return move, watch


class Player:
    """Thread the plan through this game only. The original player owns all other decisions."""

    def __init__(self, base):
        self.base = base
        self.actor = base.actor

    def step(self, own, side, first, events, pending=None):
        if isinstance(pending, Watch):
            v = reconstruct(own, side, first, events)
            turn = continue_watch(v, pending)
            if turn:
                return rotate(turn[0], side), turn[1]
            pending = None
        action, state = self.base.step(own, side, first, events, pending)
        if pending is not None or state is not None or not events or events[-1][3] != 1:
            return action, state
        v = reconstruct(own, side, first, events)
        if v.history[-1][4] != 11:
            return action, state
        plan = select(self.base, v, rotate(action, side))
        return (rotate(plan[0], side), plan[1]) if plan else (action, state)
