"""Compare the same flag commitment with waiting, including the failed raids."""

import torch

from junqi._engine import extended_defence
from junqi.models.policy import encode
from junqi.models.pursuit import encode as tokens
from junqi.models.pursuit import probabilities, routes
from junqi.search.attack import prove
from junqi.search.balanced import assignments
from junqi.search.blockade import analyze
from junqi.search.endgame import terminal_moves
from junqi.search.evidence import ORIGINS, Evidence
from junqi.search.opportunity import incumbent
from junqi.search.rescue import Defence
from junqi.search.safety import choices
from junqi.search.sampling import opening
from junqi.search.tree import Simulation, estimates


def screen(v, original, options, *, require_three=False):
    d = Defence(v)
    g = d.guard
    if g.danger or g.forced or original in g.probes or prove(v, g.known)[1]:
        return set()
    wins, losses, _ = terminal_moves(v, g)
    if wins:
        return set()
    safe = (set(options) & choices(v, guard=g)) - losses - g.hangs - g.losses - g.waste
    for depth in (1, 2, 3):
        if not safe:
            return set()
        if depth == 3 and require_three:
            # The same three-round proof as Defence.check, but a capture
            # can branch on several outcomes and exhaust its default fuel.
            safe = {
                m
                for m in safe
                if extended_defence(
                    v.board, d.masks, v.quiet, m, depth, True, 1_000_000
                )
            }
        elif d.check([original], depth, True):
            safe = d.check(sorted(safe), depth, True)
        else:
            safe -= d.check(sorted(safe), depth, False)
    return {m for m in safe if not analyze(v, m).can_lose}


def continue_games(actor, sims):
    """Both players grab visible flags and contest an occupied flag entrance.

    Defenders see their own ranks but not the rank of an intruder. Never
    consult which hypothetical army we are in to choose the winning response.
    """
    live = [s for s in sims if not s.game.is_terminal()]
    if not live:
        return
    views = [s.decision() for s in live]
    policy = actor(encode(views, informed=True)).tolist()
    for s, v, scores in zip(live, views, policy, strict=True):
        flag = v.board.index(12)

        def key(i, v=v, flag=flag, scores=scores):
            _, b = v.actions[i]
            return (
                v.board[b] == -12,
                v.board[b] < 0 and b in (flag - 1, flag + 1, flag - 5),
                scores[i],
            )

        idx = max(range(len(v.actions)), key=key)
        s.move(v.actions[idx])


def outcomes(actor, v, ev, actions, pred, tag):
    try:
        samples = assignments(v, ev, pred, tag=tag, count=16)
    except ArithmeticError:
        return None
    sims = []
    for ranks in samples:
        initial = opening(v)
        for t, r in zip(ORIGINS, ranks, strict=True):
            initial[t] = -r
        for m in actions:
            s = Simulation(initial, v.history)
            s.move(m)
            sims.append(s)
    margins = []
    for ply in range(2, 9):
        continue_games(actor.search.replies if ply <= 3 else actor, sims)
        if ply in (4, 8):
            values = list(estimates(actor.search, sims))
            delta = [y - x for x, y in zip(values[::2], values[1::2], strict=True)]
            margins.append(delta)
    return samples, margins


def compare(actor, v, ev, actions, pred, tag):
    result = outcomes(actor, v, ev, actions, pred, tag)
    if result is None:
        return None
    return [sum(delta) / len(delta) for delta in result[1]]


@torch.no_grad()
def propose(model, v, scores):
    ms = routes(v)
    if not ms or scores.count(max(scores)) != 1:
        return
    original = v.actions[scores.index(max(scores))]
    if original in ms:
        return
    ev = Evidence(v.history, stable_sampling=True)
    prob = probabilities(model, v, ev, ms)
    candidates = [m for m, p in zip(ms, prob, strict=True) if p >= 0.35]
    if not candidates:
        return
    safe = screen(v, original, candidates)
    if not safe:
        return
    idx = max(
        (k for k, m in enumerate(ms) if m in safe),
        key=lambda k: (prob[k], scores[v.actions.index(ms[k])]),
    )
    return {"moves": [original, ms[idx]], "probability": prob[idx]}


@torch.no_grad()
def verify(model, actor, v, plan):
    ev = Evidence(v.history, stable_sampling=True)
    tables = (
        model(torch.tensor([tokens(ev, v)], dtype=torch.float32))[0].tolist(),
        incumbent(actor.search, v, ev),
    )
    return [
        compare(actor, v, ev, plan["moves"], pred, "pursuit-" + str(k))
        for k, pred in enumerate(tables)
    ]


def accept(plan, check):
    if check is None:
        return plan["probability"] >= 0.65
    return len(check) == 2 and all(pair and min(pair) > 0.02 for pair in check)


@torch.no_grad()
def clear_support(search, v, plan):
    """Require a mine-free entry and corroboration from the incumbent belief."""
    from junqi.models.pursuit import conditions, estimate, mask
    from junqi.search.sampling import supported

    if plan["probability"] < 0.8:
        return False
    m = plan["moves"][1]
    ev = Evidence(v.history, stable_sampling=True)
    if 11 in supported(ev).get(m[1], ()):
        return False
    pred = torch.tensor([incumbent(search, v, ev)])
    query = torch.tensor([mask(conditions(v, ev, m))])
    return estimate(pred, query).item() > 0.5


def adds_mine_risk(v, actions):
    """Do not start a blind non-engineer raid where none was planned."""
    from junqi.search.sampling import supported

    known = supported(Evidence(v.history))

    def exposed(move):
        i, j = move
        return v.board[i] != 1 and 11 in known.get(j, ())

    original, alternative = actions
    return exposed(alternative) and not exposed(original)


def prefer_attack(search, actor, v, plan):
    if search.clear_raid:
        if clear_support(search, v, plan):
            return True
        if not search.follow_raid or adds_mine_risk(v, plan["moves"]):
            return False
    check = verify(search.pursuit, actor, v, plan) if search.follow_raid else None
    return accept(plan, check)


def reconsider(search, actor, v, scores):
    if search.arsenal is not None:
        from junqi.search.arsenal import recommend

        candidate = recommend(search, actor, v, scores, ablate=search.ablate_arsenal)
        if candidate and candidate["use"]:
            return [float(m == candidate["moves"][1]) for m in v.actions]
        return scores
    plan = propose(search.pursuit, v, scores)
    if plan and prefer_attack(search, actor, v, plan):
        return [float(m == plan["moves"][1]) for m in v.actions]
    return scores
