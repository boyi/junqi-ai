"""Look for engineer routes before sending an officer onto a likely mine."""

from junqi._engine import moves
from junqi.envs.game import CAMPS


def opens_route(board, action, target):
    """Can an engineer reach the target if the officer steps into camp?"""
    i, j = action
    if j not in CAMPS or board[j]:
        return False
    after = list(board)
    after[i], after[j] = 0, board[i]
    return any(y == target and after[x] == 1 for x, y in moves(after, 0))


def clearance_prior(v, guard, prior, risks, prediction, *, flag_route=False):
    if guard.forced or guard.danger or v.quiet >= 68:
        return prior
    board = v.board
    suspects = {
        j
        for j, ranks in guard.known.items()
        if j < 10 and 11 in ranks and 12 not in ranks and prediction[j][10] >= 0.5
    }
    attacks = {
        k
        for k, (i, j) in enumerate(v.actions)
        if prior[k] and j in suspects and 2 <= board[i] <= 9
    }
    if not attacks:
        return prior
    alternatives = [k for k, p in enumerate(prior) if p and k not in attacks]
    if not alternatives:
        return prior

    best = min(risks.get(v.actions[k], 0) for k in alternatives)
    safe = [k for k in alternatives if risks.get(v.actions[k], 0) == best]
    weights = prior.copy()
    for k in attacks:
        src, target = v.actions[k]
        if best:
            # Every move exposes the flag. Prefer a less exposed defence
            # over a probable mine, but never promote a risky detour.
            if best < risks.get(v.actions[k], 0) and prediction[target][10] >= 0.65:
                weights[k] *= 0.02
                for a in safe:
                    weights[a] = max(weights[a], prior[k])
            continue
        engineers = {a for a, (i, j) in enumerate(v.actions) if board[i] == 1 and j == target}
        if engineers:
            plans = [a for a in safe if a in engineers]
        else:
            # This is a possible route. The opponent can still interfere.
            plans = [
                a
                for a in safe
                if v.actions[a][0] == src and opens_route(board, v.actions[a], target)
            ]
        # If there is no route, require stronger evidence before delaying.
        # The identity is uncertain, so keep a nonzero weight.
        if plans or prediction[target][10] >= 0.65:
            weights[k] *= 0.02
            priority = 1.5 * prior[k]
            # A very likely mine immediately in front of a known flag can
            # justify opening the railway even when the blocked attack has
            # a tiny prior. Only promote routes already screened for safety.
            if (
                flag_route
                and guard.known.get(target - 5) == {12}
                and prediction[target][10] >= 0.8
            ):
                priority = max(priority, 2.5 * max(prior[a] for a in safe))
            for a in plans:
                weights[a] = max(weights[a], priority)
    return weights


def reconsider(v, guard, evidence, pred, revised, posterior, dist):
    """Recheck the final assault after search, including unvisited engineers."""
    from junqi.search.horizon import permit
    from junqi.search.posterior import eligible, update

    top = max(dist)
    first = v.actions[dist.index(top)]
    if dist.count(top) != 1 or not eligible(v, guard, first):
        return dist
    target = first[1]
    engineers = [
        m for m in v.actions if m[1] == target and v.board[m[0]] == 1
    ]
    if not engineers:
        return dist
    # Contact/cover can select a different assault after the earlier mine
    # pass. Use the original rank predictions if no posterior was built.
    if revised is pred:
        revised = update(v, evidence, pred, posterior, require_breach=False)
    # A stationary rear token's original row is its cell. Use the same
    # threshold as clearance_prior, now with the joint mine posterior.
    if revised[target][10] < 0.5:
        return dist
    for move in sorted(engineers):
        if permit(v, guard, (first, move)):
            result = list(dist)
            i, j = map(v.actions.index, (first, move))
            result[i], result[j] = result[j], result[i]
            return result
    return dist
