"""Compare contact with holding the position, using only a masked view."""

from junqi.envs.game import BASES
from junqi.models.swing import design
from junqi.search.attack import prove
from junqi.search.blockade import analyze
from junqi.search.containment import mobility_bounds
from junqi.search.endgame import mobile, terminal_moves
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard
from junqi.search.rescue import Defence
from junqi.search.safety import choices

CHECKPOINTS = (12, 24, 48, 68, 69)


def offers(v, prior):
    if not any(v.board[j] < 0 for i, j in v.actions):
        return None
    ev = Evidence(v.history, stable_sampling=True)
    g = Guard(v, ev)
    if (
        g.forced
        or g.probes
        or g.danger
        or terminal_moves(v, g)[0]
        or prove(v, g.known)[1]
    ):
        return None
    safe = choices(v, guard=g) - g.losses - g.hangs - g.waste
    order = sorted(
        (m for m in v.actions if m in safe),
        key=dict(zip(v.actions, prior, strict=True)).__getitem__,
        reverse=True,
    )
    quiet = [m for m in order if not v.board[m[1]] and m[1] not in BASES]
    attacks = [m for m in order if v.board[m[1]] < 0]
    if not quiet or not attacks:
        return None
    return [quiet[0], *attacks[:3]]


def alternatives(v, old, prior):
    """Use the actual 061 quiet move when available. Never rerank two attacks."""
    if v.quiet not in CHECKPOINTS or old[1] in BASES and not v.board[old[1]]:
        return None
    proposed = offers(v, prior)
    if not proposed or (v.board[old[1]] and old not in proposed):
        return None
    if analyze(v, old).can_win:
        return None
    quiet = proposed[0] if v.board[old[1]] else old
    moves = [quiet, *proposed[1:]]
    held = Defence(v).check(moves, 2, True)
    good = [m for m in moves if m in held and not analyze(v, m).can_lose]
    if len(good) < 2 or old not in good or quiet not in good:
        return None
    return good


def expendable(v, move, lead):
    """Even after a loss keep the count lead, engineers and strongest ranks."""
    rank = v.board[move[0]]
    return (
        v.quiet in (68, 69)
        and lead >= 2
        and 1 < rank < 9
        and any(i not in BASES and rank < r <= 9 for i, r in enumerate(v.board))
    )


def select(search, v, old, prior):
    # Early estimates are noisy and spending a tempo has unknown value.
    # Only intervene in the late windows, with a proven count advantage
    # for initiating a new fight (not a claim about piece strength).
    if v.quiet not in (48, 68, 69):
        return old
    attack = bool(v.board[old[1]])
    low, high = mobility_bounds(Evidence(v.history))
    count = mobile(v.board, 0)
    if (attack and count > low) or (not attack and count <= high):
        return old
    candidates = alternatives(v, old, prior)
    if candidates is None:
        return old
    quiet, *contacts = candidates
    x, mass = design(search, v, quiet, contacts)
    estimates = search.swing.estimate(x, mass).tolist()
    if attack:
        return quiet if max(estimates[contacts.index(old)]) <= -0.10 else old

    # On our last possible turn, also price the loss branch on its own.
    # No sacrifice to reset the clock earlier. Ties keep prior order.
    margin = 0.05 if v.quiet >= 68 else 0.10
    allowed = []
    for i, m in enumerate(contacts):
        value = min(estimates[i])
        if value < margin:
            continue
        if mass[i, :, 1].max() >= 0.5:
            if not expendable(v, m, count - high):
                continue
            if search.swing(x[i, 1]).item() < margin:
                continue
        allowed.append((m, value))
    return max(allowed, key=lambda pair: pair[1])[0] if allowed else old


def reconsider(search, v, result, prior):
    old = v.actions[result.index(max(result))]
    chosen = select(search, v, old, prior)
    if chosen == old:
        return result
    return [float(m == chosen) for m in v.actions]
