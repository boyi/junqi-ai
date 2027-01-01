"""In-place human audit. Original 114 histories are never counted as games by 140."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch
from junqi._engine import Game, moves

from junqi import challenge140
from junqi.envs.game import private_setup, reconstruct, rotate
from junqi.search import advance140, proven_rescue, pursuit, pursuit_trap
from junqi.search.clean_capture import conceded
from junqi.search.evidence import combat
from junqi.search.guard import after
from junqi.search.rescue import Defence
from scripts import reexposure_games as games
from scripts import reexposure_match as match
from scripts.reexposure_audit import free, positions
from scripts.reexposure_proof import rows


def replay(b, f, h, m):
    g = Game(b, f)
    for e in h:
        if g.step(tuple(e[1:3])) != list(e):
            raise ValueError("bad prefix")
    if g.step(m)[3]:
        raise ValueError("expected quiet move")
    if g.is_terminal():
        return set()
    return free(g.get_global_state()[0], g.get_legal_actions())


@torch.no_grad()
def evaluate(base, own, f, h, m):
    v = reconstruct(own, 0, f, h)
    new = proven_rescue.alternative(base.actor, v, m)
    reference = base.step(own, 0, f, h)
    player = proven_rescue.Player(base)
    changed = player.step(own, 0, f, h)
    for args in match.test_views(v, f, h):
        if proven_rescue.alternative(base.actor, reconstruct(*args), m) != new:
            raise ValueError("changed under hidden swap")
        for agent, expected in ((base, reference), (player, changed)):
            action, post = agent.step(*args)
            if (rotate(action, args[1]), post) != expected:
                raise ValueError("changed under seat swap")
    if reference == (m, advance140.State()) and new and changed[0] != new:
        raise ValueError("missed alternative")
    return new, reference[0], changed[0]


def take_safely(v, d):
    """Sufficient condition even if the victim is any of its compatible ranks.

    Use an overestimate of every *other* enemy's rank choices after combat.
    Only 6..9 can take an officer outright, all with ordinary movement.
    """
    g = d.guard
    for i, j in v.actions:
        if j not in g.known:
            continue
        outcomes = {combat(v.board[i], r) for r in g.known[j]}
        if 2 in outcomes or not d.check([(i, j)], 1, True):
            continue
        for out in outcomes - {4}:
            b = after(g.possible, i, j)
            if out == 3:
                b[j] = 0
            for k, rs in g.known.items():
                if k != j:
                    b[k] = -max((r for r in rs if 6 <= r <= 9), default=10)
            # A dummy bomb preserves occupancy but cannot take an officer cleanly.
            if free(b, moves(b, 1)):
                break
        else:
            yield i, j


def same_reply(base, b, f, h, selected):
    """Condition on the recorded quiet response only if still legal. No game outcome."""
    dest, state = selected
    if state != advance140.State():
        raise ValueError("interrupted plan")
    env = Game(b, f)
    for e in h[:-2]:
        if env.step(tuple(e[1:3])) != list(e):
            raise ValueError("changed prefix")
    move = env.step(dest)
    if move[3]:
        raise ValueError("changed to a capture")
    x = {
        "prior_clean": env.is_terminal()
        or not free(env.get_global_state()[0], env.get_legal_actions())
    }
    response = tuple(h[-1][1:3])
    if env.is_terminal() or response not in env.get_legal_actions():
        return x
    reply = env.step(response)
    if list(reply) != list(h[-1]) or env.is_terminal():
        return x
    prefix = h[:-2] + [move, reply]
    own = private_setup(b, 0)
    v = reconstruct(own, 0, f, prefix)
    agent = pursuit_trap.Player(base)
    follow = agent.step(own, 0, f, prefix, state)
    match.verify_choice(agent, match.test_views(v, f, prefix), state, follow)
    x["same_reply"] = True
    g = Defence(v).guard
    x["exit"] = any(not v.board[m[1]] and not conceded(g, m) for m in v.actions)
    x["follow_contact"] = bool(v.board[follow[0][1]])
    x["follow_obvious"] = not x["follow_contact"] and bool(conceded(g, follow[0]))
    both = pursuit_trap.Combined(base)
    together = both.step(own, 0, f, prefix, state)
    match.verify_choice(both, match.test_views(v, f, prefix), state, together)
    x["combined_changed"] = together[0] != follow[0]
    if not v.board[together[0][1]]:
        x["combined_quiet_clean"] = not replay(b, f, prefix, together[0])
    e = env.step(follow[0])
    x["follow_attack_loss"] = e[3] == 2
    x["follow_no_free_capture"] = env.is_terminal() or not free(
        env.get_global_state()[0], env.get_legal_actions()
    )
    return x


def buffer(base, b, f, h):
    """Evaluate both decisions with the original reply held fixed."""
    agent = pursuit_trap.Buffer(base)
    own = private_setup(b, 0)
    p = h[:-2]
    first, z = agent.step(own, 0, f, p)
    v = reconstruct(own, 0, f, p)
    match.verify_choice(agent, match.test_views(v, f, p), None, (first, z))
    out = {"buffer_switched": first != tuple(h[-2][1:3])}
    env = Game(b, f)
    for e in p:
        env.step(tuple(e[1:3]))
    move = env.step(first)
    reply = tuple(h[-1][1:3])
    out["buffer_initial"] = not move[3] and (
        env.is_terminal()
        or not free(env.get_global_state()[0], env.get_legal_actions())
    )
    if (
        env.is_terminal()
        or reply not in env.get_legal_actions()
        or env.step(reply) != list(h[-1])
        or env.is_terminal()
    ):
        return out
    p = p + [move, h[-1]]
    v = reconstruct(own, 0, f, p)
    m, s = agent.step(own, 0, f, p, z)
    match.verify_choice(agent, match.test_views(v, f, p), z, (m, s))
    out["buffer_same"] = True
    out["buffer_hold"] = bool(Defence(v).check([m], 2, True))
    out["buffer_known"] = not v.board[m[1]] and bool(conceded(Defence(v).guard, m))
    outcome = env.step(m)[3]
    out["buffer_contact"] = bool(outcome)
    out["buffer_lost"] = outcome == 2
    out["buffer_trade"] = outcome == 3
    out["buffer_clean"] = env.is_terminal() or not free(
        env.get_global_state()[0], env.get_legal_actions()
    )
    return out


def previous(b, own, f, h):
    if len(h) < 2:
        return {}
    v = reconstruct(own, 0, f, h[:-2])
    d = Defence(v)
    old = tuple(h[-2][1:3])
    sure = not v.board[old[1]] and bool(conceded(d.guard, old))
    quiet = not v.board[old[1]]
    base = games.ev.web.player
    preempt = pursuit_trap.Player(base)
    action = preempt.step(own, 0, f, h[:-2])
    original = base.step(own, 0, f, h[:-2])[0]
    switched = original == old and action[0] != old
    if switched:
        together = pursuit_trap.Combined(base)
        if together.step(own, 0, f, h[:-2]) != action:
            raise ValueError("different first move")
        match.verify_choice(together, match.test_views(v, f, h[:-2]), None, action)
    match.verify_choice(preempt, match.test_views(v, f, h[:-2]), None, action)
    return {
        **(buffer(base, b, f, h) if switched and not h[-1][3] else {}),
        **(same_reply(base, b, f, h, action) if switched and not h[-1][3] else {}),
        "trap_reply": quiet and tuple(h[-1][1:3]) in pursuit_trap.traps(d.guard, old),
        "prior_same": original == old,
        "prior_switched": switched,
        "prior_contact": bool(v.board[old[1]]),
        "prior_hang": sure,
        "prior_reply_capture": h[-1][3] != 0,
        "prior_attack_option": bool(list(take_safely(v, d))),
    }


def defenses(v, old):
    d = Defence(v)
    g = d.guard
    if not conceded(g, old):
        raise ValueError("expected a proven threat")
    legal = [a for a in v.actions if not v.board[a[1]] and not conceded(g, a)]
    allowed = [a for a in legal if a in g.allowed]
    viable = pursuit.screen(v, old, allowed) if allowed else set()
    return {
        "safe_contact": bool(list(take_safely(v, d))),
        "has_contact": any(v.board[j] for i, j in v.actions),
        "no_quiet": not legal,
        "no_allowed": not allowed,
        "forced": bool(g.forced or g.probes or g.danger),
        "no_screened": not viable,
        "forced_loss": d.check(v.actions, 3, False) == set(v.actions),
    }


def explain(b, f, h):
    own = private_setup(b, 0)
    for name, t, _, hit in rows(b, f, h):
        if name != "ours":
            continue
        m = tuple(h[t][1:3])
        new, raw, chosen = evaluate(games.ev.web.player, own, f, h[:t], m)
        fresh = replay(b, f, h[:t], new) if new else None
        yield {
            "taken": hit,
            "old": m,
            "alternative": new,
            "clean": fresh == set(),
            "raw": raw,
            "chosen": chosen,
            "coverage": {
                **defenses(reconstruct(own, 0, f, h[:t]), m),
                **previous(b, own, f, h[:t]),
            },
        }


def summarize(items):
    c = Counter()
    for b, f, h in items:
        c["games"] += 1
        for row in explain(b, f, h):
            same = row["old"] == row["raw"]
            for k, v in {
                **row["coverage"],
                "detectable": True,
                "alternative": row["alternative"],
                "cleared": row["clean"],
                "same": same,
                "same_and_changed": same and row["chosen"] != row["raw"],
            }.items():
                if v:
                    c[k] += 1
                    c[k + "_taken"] += row["taken"]
    return c


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    games.ev.web.player = challenge140.load()[1].player
    print(json.dumps(summarize(positions(args.path, "human")), sort_keys=True))
