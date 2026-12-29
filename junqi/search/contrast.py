"""Only reconsider a legal attack after the frozen search has selected it."""

import torch

from junqi.models.contrast import SAMPLES, rollout
from junqi.search.commitment import MIN_GAIN, proposal


def by_source(net, x, extra):
    """Combine matched draws without giving one posterior both votes."""
    combined = torch.cat((x, extra))
    groups = [combined[combined[:, 8] == source] for source in (1, 0)]
    if any(len(group) != 2 * SAMPLES for group in groups):
        raise ValueError("incomplete contrast batches")
    return net(torch.stack(groups))[0].tolist()


@torch.no_grad()
def evaluate(actor, v, original, prior=None):
    plan = proposal(actor, v, original, prior)
    if not plan or plan["x"][0] >= 0.8:
        return None
    scenarios = None
    try:
        search = getattr(actor, "search", None)
        recapture = getattr(search, "recapture", None)
        breadth = getattr(search, "breadth", None)
        guarded = breadth is not None and breadth[0] in ("guarded", "stable")
        if guarded or (recapture is not None and recapture[0] == "robust"):
            from junqi.models.recapture import combine, simulate

            scenarios = simulate(actor, v, plan["moves"], "paired063")
            x = combine(*scenarios, "average")
        else:
            x = rollout(actor, v, plan["moves"])
    except ArithmeticError:
        # Near-singular rank distributions may not admit stable rounding.
        # Never decide on just one of the two sample batches.
        return None
    gain, battle = actor.search.contrast(x[None])
    use = gain.item() > MIN_GAIN
    checks = []
    if use and scenarios is not None:
        alternate = combine(*scenarios, "challenge")
        checks = [actor.search.contrast(alternate[None])[0].item()]
        use = checks[0] >= 0 if guarded else checks[0] > MIN_GAIN
    if use and getattr(search, "threats", None) in ("remote", "full"):
        from junqi.search.threats import confirm

        try:
            verified, _ = confirm(actor, v, plan["moves"])
        except ArithmeticError:
            return None
        checks.append(verified)
        use = verified >= 0
    if use and guarded and breadth[0] == "stable":
        from junqi.models.breadth import leave_pairs_out

        checks.append(leave_pairs_out(actor.search.contrast, x).amin().item())
        use = checks[-1] > MIN_GAIN
    if use and getattr(actor.search, "entry_leaf_check", False):
        # Require the final unweighted estimates to support
        # the direction of the trained, multi-horizon correction.
        checks = [(x[:, -1] - x[:, -2]).mean().item()]
        use = checks[0] > MIN_GAIN
    if use and actor.search.confirm_contrast:
        try:
            extra = rollout(actor, v, plan["moves"], tag="confirm063")
        except ArithmeticError:
            return None
        checks = by_source(actor.search.contrast, x, extra)
        use = all(delta > MIN_GAIN for delta in checks)
    return {
        "moves": plan["moves"],
        "gain": gain.item(),
        "reply": battle[0].tolist(),
        "use": use,
        "checks": checks,
    }


def reconsider(actor, v, scores, prior):
    original = v.actions[scores.index(max(scores))]
    result = evaluate(actor, v, original, prior)
    if not result or not result["use"]:
        return scores
    return [float(m == result["moves"][1]) for m in v.actions]
