"""Check for short forcing threats, then follow through from public observations."""

from junqi._engine import defence_lines
from junqi.envs.game import reconstruct
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard, prefer
from junqi.search.sampling import opening


class Defence:
    def __init__(self, v, guard=None):
        self.v = v
        self.guard = guard if guard is not None else Guard(v, Evidence(v.history))
        self.masks = [0] * 60
        for cell, ranks in self.guard.known.items():
            self.masks[cell] = sum(1 << r for r in ranks)

    def check(self, moves, depth, hold):
        v = self.v
        result = defence_lines(v.board, self.masks, v.quiet, moves, depth, hold)
        return {m for m, ok in zip(moves, result, strict=True) if ok}

    def past(self, turns):
        """Recover a previous own decision without a game ID or cross-match cache."""
        v = self.v
        n = len(v.history) - 2 * turns
        if n < 0:
            return None
        events = [(*e[:4], *e[5:]) for e in v.history[:n]]
        old = reconstruct(opening(v), 0, v.history[0][0], events)
        return Defence(old), v.history[n][1:3]

    def pending(self, required, baseline):
        # A previously played defence with an available losing alternative
        # commits us to surviving the remaining replies, even if the new
        # proposal only risks losing against *some* compatible armies.
        for back in range(1, 4 - required):
            last = self.past(back)
            if last is None:
                break
            old, move = last
            depth = required + back
            if not old.check([move], depth, True):
                continue
            threats = old.check(old.v.actions, depth, False)
            # The strict variant verifies that the unmodified policy would
            # actually have walked into the threat. Re-evaluate on the old
            # public prefix, with rescue disabled, without mutable match state.
            if threats and (baseline is None or baseline(old.v) in threats):
                return True
        return False

    def alternatives(self, move, baseline=None):
        """Give priority to continuing a defence and escaping a proven loss."""
        actions = self.v.actions
        if len(actions) == 1 or move in self.guard.wins:
            return None
        # Check a prior commitment only when the current proposal risks
        # violating it. No timeout or failed proof counts as a safe move.
        for depth in (2, 1):
            if self.check([move], depth, True):
                break
            if self.pending(depth, baseline):
                held = self.check(actions, depth, True)
                if held:
                    return depth, "follow", held
        for depth in (1, 2, 3):
            if self.check([move], depth, False):
                held = self.check(actions, depth, True)
                if held:
                    return depth, "escape", held
                break
        return None


def defend(v, guard, result, prior, baseline=None, *, extend=False):
    proof = Defence(v, guard)
    move = v.actions[result.index(max(result))]
    report = proof.alternatives(move, baseline)
    if report is None:
        return result
    depth, _, held = report
    if depth == 1:
        held = proof.check(sorted(held), 2, True) or held

    def best(candidates):
        allowed = prefer(candidates, guard.allowed)
        allowed = prefer(allowed, guard.legal - guard.losses)
        allowed = prefer(allowed, guard.legal - guard.hangs)
        return max(
            (i for i, m in enumerate(v.actions) if m in allowed),
            key=lambda i: (result[i], prior[i]),
        )

    idx = best(held)
    # The replacement itself can still have a forcing loss on the third
    # reply. Keep all earlier commitments, and require both certificates.
    if extend and depth < 3 and proof.check([v.actions[idx]], 3, False):
        longer = proof.check(sorted(held), 3, True)
        if longer:
            idx = best(longer)
    return [float(i == idx) for i in range(len(prior))]
