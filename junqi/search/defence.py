"""Protect the camp covering the flag against nearby intruders."""


def camp_prior(v, guard, prior, risks):
    """Promote a local defence to the search shortlist.

    A mine stops an officer, but an engineer can clear it while that officer
    waits in a safe camp. Occupying the camp ourselves both denies this route
    and leaves a defender adjacent to the rail directly above the flag.
    """
    if guard.forced or guard.danger or 12 not in v.board or v.quiet >= 68:
        return prior
    camp = v.board.index(12) - 10
    if v.board[camp] < 0:
        return prior
    # All eight entrances are one road step. Enemy pieces that have crossed
    # into this half must be mobile, regardless of their exact identity.
    near = [camp + d for d in (-6, -5, -4, -1, 1, 4, 5, 6) if camp + d in guard.known]
    if not near:
        return prior
    strongest = max(max(guard.known[x]) for x in near)
    urgent = any(min(guard.known[x]) >= 5 for x in near)
    # Never promote a move that opens another route to the flag. Do not
    # demote a retreat when it is the only way to reduce immediate danger.
    if not any(p and not risks.get(a, 0) and a[0] != camp for a, p in zip(v.actions, prior)):
        return prior
    peak = max(prior)
    weights = prior.copy()
    for k, (i, j) in enumerate(v.actions):
        if not prior[k]:
            continue
        if j == camp and not risks.get((i, j), 0):
            rank = v.board[i]
            # An officer can stop a railway engineer without opening the
            # entrance. A strong enough guard can trade with the intruder too.
            strength = 1.5 if rank >= min(strongest, 9) else 1.0 if rank > 1 else 0.5
            weights[k] = max(prior[k], peak * strength * (2 if urgent else 0.65))
        elif i == camp and j not in guard.known:
            weights[k] *= 0.05
    return weights
