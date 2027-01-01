"""Server-side aggregates only. Never count a replayed decision as a new human game."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch
from junqi._engine import Game

from junqi import challenge140
from junqi.envs.game import private_setup, reconstruct
from junqi.search import (
    advance140,
    attack_cost,
    clear_cost,
    cover_cost,
    exit_cost,
    pursuit_trap,
    response_cost,
)
from junqi.search.clean_capture import conceded
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard
from scripts import reexposure_match as match
from scripts.reexposure_audit import audit, free, human


def compare(players, own, f, h):
    """Start every shadow comparison at the recorded prefix without commitments."""
    v = reconstruct(own, 0, f, h)
    raw, post = players[0].step(own, 0, f, h)
    choices = [raw]
    for agent in players[1:]:
        if post != advance140.State() or v.board[raw[1]]:
            choices.append(raw)
            continue
        choices.append(agent.change(v, raw) or raw)
    if len(set(choices)) > 1:
        for agent, m in zip(players, choices, strict=True):
            match.verify_choice(agent, match.test_views(v, f, h), None, (m, post))
    return choices


def grade(g, move):
    e = g.step(move)
    return (
        e,
        bool(
            not g.is_terminal() and free(g.get_global_state()[0], g.get_legal_actions())
        ),
    )


def replay(player, board, f, h, m, reply):
    """Referee an alternative. Hold the opponent's recorded action fixed only when legal."""
    env = Game(board, f)
    for e in h:
        if env.step(tuple(e[1:3])) != e:
            raise ValueError("invalid prefix")
    first, risk = grade(env, m)
    if first[3]:
        raise ValueError("expected quiet move")
    result = Counter(exposed=int(risk))
    if (
        not reply
        or env.is_terminal()
        or tuple(reply[1:3]) not in env.get_legal_actions()
    ):
        return result
    event = env.step(tuple(reply[1:3]))
    if event != reply or env.is_terminal():
        return result
    result["same_reply"] += 1
    own = private_setup(board, 0)
    prefix = h + [first, event]
    v = reconstruct(own, 0, f, prefix)
    move, state = player.step(own, 0, f, prefix)
    match.verify_choice(player, match.test_views(v, f, prefix), None, (move, state))
    hit, risk = grade(env, move)
    result["follow_exposed"] += risk
    result["follow_trade"] += hit[3] == 3
    result["follow_lost"] += hit[3] == 2
    result["follow_known"] += not hit[3] and bool(
        conceded(Guard(v, Evidence(v.history)), move)
    )
    return result


@torch.no_grad()
def tally(base, items):
    players = (
        base,
        pursuit_trap.Combined(base),
        attack_cost.Player(base),
        response_cost.Player(base),
        cover_cost.Player(base),
        clear_cost.Player(base),
        exit_cost.Player(base),
    )
    result = Counter()
    for b, f, h in items:
        result["games"] += 1
        own = private_setup(b, 0)
        hit = {t for t, _, _, taken in audit(b, f, h) if taken}
        for t, e in enumerate(h):
            if e[0]:
                continue
            result["decisions"] += 1
            actual = tuple(e[1:3])
            actions = compare(players, own, f, h[:t])
            raw, combo, new, forecast, cover, clear, plan = actions
            result["raw_match"] += raw == actual
            if raw == combo:
                if any(a != raw for a in actions):
                    raise ValueError("changed without offer")
                continue
            result["offers"] += 1
            result["at_recorded_move"] += raw == actual
            result["at_hit"] += raw == actual and t in hit
            result["before_hit"] += raw == actual and t + 2 in hit
            result["different"] += combo != new
            result["kept"] += new == raw
            result["changed_before_hit"] += (
                raw == actual and t + 2 in hit and combo != new
            )
            result["forecast_difference"] += new != forecast
            result["cover_difference"] += forecast != cover
            result["expanded"] += cover != clear
            result["plan_difference"] += cover != plan
            if new != combo:
                view = reconstruct(own, 0, f, h[:t])
                guard = Guard(view, Evidence(view.history))
                result["changed_rescue"] += bool(conceded(guard, raw))
                result["preserved_contacts"] += bool(
                    attack_cost.contacts(guard, new)
                    - attack_cost.contacts(guard, combo)
                )
            for name, agent, m in zip(
                ("base", "combo", "new", "forecast", "cover", "clear", "plan"),
                players,
                actions,
                strict=True,
            ):
                reply = h[t + 1] if t + 1 < len(h) else None
                flags = replay(agent, b, f, h[:t], m, reply)
                for k, count in flags.items():
                    result[name + "_" + k] += count
                    if raw == actual and t + 2 in hit:
                        result[name + "_before_hit_" + k] += count
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    base = challenge140.load()[1].player
    match.ev.web.player = base
    print(json.dumps(tally(base, human(args.folder)), sort_keys=True))
