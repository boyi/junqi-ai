"""Reconstruct an earlier two-turn retreat using only its public prefix."""

from copy import copy

from junqi._engine import joint_defence
from junqi.agents.inference import neural_prior
from junqi.search.attack import prove
from junqi.search.blockade import analyze
from junqi.search.endgame import terminal_moves
from junqi.search.refuge import armies, evaluate, failures
from junqi.search.rescue import Defence
from junqi.search.safety import choices


def previous(search, actor, proof):
    """Replay the original proposal without an episode cache or recursion."""
    old, played = proof.past(1)
    v = old.v
    baseline = copy(search)
    baseline.refuge = None
    prior = neural_prior(actor, v)
    weights = baseline.refine(actor, v, prior)
    move = v.actions[weights.index(max(weights))]
    if move == played:
        return None
    mode = "tie" if search.refuge == "tie" else "reserve"
    plan = evaluate(search, v, move, prior, mode)
    if not plan or not plan["selected"] or plan["moves"][plan["selected"]] != played:
        return None
    return v, played


def replies(search, old, played, event):
    rows = armies(search, old)
    (lost,) = failures(old, [played], rows, 2)
    live = [r for i, r in enumerate(rows) if i not in lost]
    if not live:
        return set()
    ok, safe = joint_defence(old.board, live, old.quiet, played, event)
    return set(safe) if ok else set()


def continuation(search, actor, v, original, target, prior):
    if (
        len(v.actions) < 2
        or len(v.history) < 2
        or v.history[-2][3] != 0
        or len({i for i, _ in v.actions}) > 2
        or v.quiet >= 69
    ):
        return None
    proof = Defence(v)
    g = proof.guard
    if g.danger or g.forced or g.wins or g.mates or proof.check([target], 1, True):
        return None
    wins, losses, _ = terminal_moves(v, g)
    if wins or prove(v, g.known)[1] or analyze(v, target).can_win:
        return None
    before = previous(search, actor, proof)
    if before is None:
        return None
    old, played = before
    seen = v.history[-1]
    event = (*seen[:4], *seen[5:])
    try:
        safe = replies(search, old, played, event)
        if not safe or target in safe:
            return None
        pool = safe & choices(v, guard=g) - losses - g.hangs - g.waste
        if not pool:
            return None
        # A change in public evidence can shift the posterior. Do not
        # trade an old hazard for a fresh immediate loss in the new draws.
        rows = armies(search, v)
    except ArithmeticError:
        return None
    ms = sorted(pool)
    current, intended, *risks = failures(v, [original, target, *ms], rows, 1)
    options = [
        m for m, r in zip(ms, risks, strict=True) if r <= current and r <= intended
    ]
    if search.refuge in ("guarded", "tie"):
        # The earlier certificate has one turn left. A follow-up can keep
        # that promise while walking into a newly provable three-turn loss.
        for depth in (1, 2, 3):
            lost = proof.check(options, depth, False)
            options = [m for m in options if m not in lost]
            if options and proof.check([target], depth, True):
                held = proof.check(options, depth, True)
                options = [m for m in options if m in held]
    if not options:
        return None
    other = max(options, key=lambda m: prior[v.actions.index(m)])
    return {
        "moves": [original, other],
        "selected": int(original != other),
        "follow": True,
        "target": target,
        "event": event,
        "safe": sorted(safe),
    }
