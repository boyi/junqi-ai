"""Exploratory follow-up after batch 134. A declined alarm does not spend the rescue."""

from scripts.rail_eval import pe, rail


def risks(actor, c, mode):
    policy = "joint" if mode == "screened" else mode
    cells = {s.source: (1,) for s in c.signals if s.accepts(policy)}
    if not cells:
        return ()
    choices, _ = pe.cover.partition(rail.Defence(c.root), actor, cells)
    # A fixed reference of one in twelve. Not a calibrated posterior.
    return tuple(d for d in choices if mode != "screened" or d.weight >= 1 / 12)


def accept(actor, c):
    return bool(risks(actor, c, "screened"))


class Screened:
    MODES = ("joint",)

    @staticmethod
    def propose(actor, v, old):
        c = rail.propose(actor, v, old)
        return c if c and accept(actor, c) else None


def reconsider(version, r, actor, offers, branch):
    approved = {t: c for t, c in offers.items() if accept(actor, c)}
    if not approved or not branch:
        return None
    if branch["at"] in approved:
        # Same first eligible decision and identical follow-up rules.
        return branch
    if max(approved) < branch["at"]:
        # The baseline controller was already committed on those turns.
        return None
    _, c, follow, h, score = pe.play(version, r, "joint", approved, strategy=Screened)
    if c:
        t = len(c.root.history)
        if t <= branch["at"]:
            raise ValueError("filtered alarm should be later")
        return {"at": t, "follow": follow, "suffix": h[t:], "score": score}
    return None
