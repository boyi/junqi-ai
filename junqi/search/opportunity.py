"""Score near-term wins and exposure on complete armies generated from View."""

import torch

from junqi._engine import opportunities
from junqi.models.opportunity import features, mask_inputs
from junqi.search.balanced import sample
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard
from junqi.search.joint import Joint
from junqi.search.minefield import blend, relevant


@torch.no_grad()
def predict(v, e, model, *, ablate=False, omit_captures=False):
    x = torch.tensor([features(v, e)], dtype=torch.float32)
    mask_inputs(x, ablate=ablate, omit_captures=omit_captures)
    return model(x)[0].tolist()


def incumbent(search, v, e):
    raw = search.distribution(e, v.history)
    rows = Joint(e, raw, search.joint).rows if search.joint else raw.tolist()
    if search.field and relevant(v, Guard(v, e)):
        rows = blend(e, rows, search.field, search.share)
    return rows


def forecasts(v, e, rows, actions, *, count=32, tag="opportunities"):
    worlds = list(sample(v, e, rows, tag=tag, count=count))
    return opportunities(worlds, v.quiet, actions)


def eligible(v):
    return len(v.actions) > 1 and len({i for i, _ in v.actions}) <= 2


def gate(v, original):
    from junqi.envs.game import BASES
    from junqi.search.attack import prove
    from junqi.search.endgame import terminal_moves
    from junqi.search.rescue import Defence
    from junqi.search.safety import choices

    d = Defence(v)
    g = d.guard
    if g.danger or g.forced or original in g.probes or prove(v, g.known)[1]:
        return set()
    wins, losses, _ = terminal_moves(v, g)
    if wins:
        return set()
    candidates = (
        choices(v, guard=g) - losses - g.losses - g.hangs - g.waste - {original}
    )
    candidates = {m for m in candidates if m[1] not in BASES}
    for depth in (1, 2, 3):
        if not candidates:
            break
        if d.check([original], depth, True):
            candidates = d.check(sorted(candidates), depth, True)
        candidates -= d.check(sorted(candidates), depth, False)
    return candidates


def gain(row):
    # Never count a different HQ per sample. Two putative flag attacks
    # sharing a move are one plan to the better-supported fixed target.
    win, _, loss, left, right = row
    return win + max(left, right) - loss


def recommend(rows, old, actions, scores, prior):
    # The two forecasters must agree about any new opportunity at the
    # flag. Use the learned forecaster to measure the cost of exposure.
    def value(a, b):
        wins = min(a[0], b[0])
        access = max(min(a[3], b[3]), min(a[4], b[4]))
        return wins + access - a[2]

    start = max(gain(rows[0]), gain(old[0]))
    # Keep a quiet draw. Do not introduce new immediate exposure for a
    # speculative flag attack, even if the net score looks promising.
    if rows[0][1] or old[0][1]:
        return 0
    best = 0
    peak = None
    for i in range(1, len(actions)):
        a, b = rows[i], old[i]
        val = value(a, b)
        if val - start < 8 or a[2] > rows[0][2] or b[2] > old[0][2]:
            continue
        key = (val, scores[i], prior[i])
        if peak is None or key > peak:
            best, peak = i, key
    return best


def protect_tie(v, k, actions, a, b, scores, prior):
    """Zero sampled danger is not proof. Break a tie on public evidence."""
    from junqi.envs.game import CAMPS
    from junqi.search.blockade import analyze
    from junqi.search.rescue import Defence

    if not k or any(a[k]) or any(b[k]):
        return k
    tied = [
        j for j in range(1, len(actions)) if j != k and not any(a[j]) and not any(b[j])
    ]
    if not tied:
        return k
    first = actions[k]
    risk = analyze(v, first)
    if not risk.can_lose or risk.can_win:
        return k
    safe = [j for j in tied if not analyze(v, actions[j]).can_lose]
    if not safe:
        return k
    d = Defence(v)
    for depth in (2, 3):
        if d.check([first], depth, True):
            held = d.check([actions[j] for j in safe], depth, True)
            safe = [j for j in safe if actions[j] in held]
            if not safe:
                return k
    return max(safe, key=lambda j: (actions[j][1] in CAMPS, scores[j], prior[j]))


def report(search, v, scores, prior):
    """Audit one proposal without access to the matching game record."""
    from junqi.search.blockade import replacements

    if not eligible(v) or scores.count(max(scores)) != 1:
        return
    original = v.actions[scores.index(max(scores))]
    forced = replacements(v, original, "forced")
    pool = forced or gate(v, original)
    if not pool:
        return
    actions = [original, *sorted(pool)]
    ids = [v.actions.index(m) for m in actions]
    s = [scores[i] for i in ids]
    p = [prior[i] for i in ids]
    if forced:
        k = max(range(1, len(actions)), key=lambda i: (s[i], p[i]))
        return {"actions": actions, "choice": k, "forced": True}
    e = Evidence(v.history, stable_sampling=True)
    a = forecasts(v, e, predict(v, e, search.opportunity), actions)
    b = forecasts(v, e, incumbent(search, v, e), actions)
    k = recommend(a, b, actions, s, p)
    if search.protect_ties:
        k = protect_tie(v, k, actions, a, b, s, p)
    return {"actions": actions, "choice": k, "learned": a, "base": b, "forced": False}


@torch.no_grad()
def reconsider(search, actor, v, scores, prior):
    if search.replace_ranks:
        from junqi.search.blockade import replacements
        from junqi.search.headquarters import reconsider as protect

        if not eligible(v) or scores.count(max(scores)) != 1:
            return scores
        first = v.actions[scores.index(max(scores))]
        forced = replacements(v, first, "forced")
        if not forced:
            pool = gate(v, first)
            if not pool:
                return scores
            second = protect(
                v, search._root(actor, v, prior, True, substitute=True), prior
            )
            return second if v.actions[second.index(max(second))] in pool else scores

    info = report(search, v, scores, prior)
    if not info or not info["choice"]:
        return scores
    chosen = info["actions"][info["choice"]]
    return [float(m == chosen) for m in v.actions]
