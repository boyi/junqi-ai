"""Post-hoc experiment. Convert a *known* flag, keeping the frozen arena separate."""

import torch

from junqi.search.endgame import terminal_moves
from junqi.search.evidence import Evidence
from junqi.search.flag_window import windows
from junqi.search.guard import Guard, entrances
from junqi.search.paired_reply import check
from scripts.window_policy import WindowSearch

ADJACENT = entrances(1) | entrances(3)


def convert(v, old):
    """Return a forced quiet attack only with a uniquely supported flag.

    Never infer the flag from a policy score. Preserve immediate victories,
    captures and already certified moves. The root search still runs afresh
    after the opponent replies.
    """
    check(v)
    if old not in v.actions:
        raise ValueError("invalid proposal")
    if v.quiet >= 68 or v.board[old[1]]:
        return old
    quiet = [m for m in v.actions if m[1] in ADJACENT and not v.board[m[1]]]
    if not quiet:
        return old
    guard = Guard(v, Evidence(v.history))
    flags = [i for i, ranks in guard.known.items() if 12 in ranks]
    if len(flags) != 1 or guard.wins or terminal_moves(v, guard)[0]:
        return old
    flag = flags[0]
    if guard.known[flag] != {12}:
        raise ValueError("inconsistent flag support")
    hits = windows(v, quiet)
    if hits.get(old):
        return old
    return next((m for m in quiet if flag in hits[m]), old)


class FinishSearch(WindowSearch):
    @torch.no_grad()
    def refine(self, actor, v, prior, *, allow_rescue=True):
        scores = super().refine(actor, v, prior, allow_rescue=allow_rescue)
        if not allow_rescue:
            return scores
        old = v.actions[scores.index(max(scores))]
        new = convert(v, old)
        return scores if new == old else [float(m == new) for m in v.actions]
