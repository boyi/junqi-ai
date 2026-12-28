"""Recover a masked quiet repeat only when every retained move provably loses."""

from junqi.models.informed import PRIOR
from junqi.search.rescue import Defence

REPEAT = tuple(PRIOR).index("break_loop")


def escape(view, live, repeated):
    if not live or not repeated:
        return None
    proof = Defence(view)
    if proof.guard.forced or proof.guard.danger:
        return None
    for depth in (1, 2, 3):
        if len(proof.check(live, depth, False)) != len(live):
            continue
        held = proof.check(repeated, depth, True)
        if held:
            return depth, held
        # A longer defence also has to survive this first losing horizon.
        break
    return None


def recover(views, data):
    """Make a new mask for this batch only. The referee is never consulted."""
    denied = (data.tactics[..., REPEAT] > 0) & ~data.mask
    indices = denied.any(1).nonzero().flatten().tolist()
    if not indices:
        return data, []
    mask = data.mask.clone()
    found = []
    for idx in indices:
        view = views[idx]
        live = [view.actions[j] for j in data.mask[idx].nonzero().flatten().tolist()]
        repeated = [view.actions[j] for j in denied[idx].nonzero().flatten().tolist()]
        result = escape(view, live, repeated)
        if result:
            depth, held = result
            mask[idx].fill_(False)
            for m in held:
                mask[idx, view.actions.index(m)] = True
            found.append((idx, depth))
    return data._replace(mask=mask), found
