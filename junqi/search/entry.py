"""Keep the pre-attack alternative available to the independent entry test."""

from copy import copy

from junqi.models.pursuit import routes


def needs_recheck(v, scores):
    # The entry test compares improvements to the current favourite. If
    # search itself selects the raid, the cost of waiting is never tested.
    return (
        -12 in v.board
        and any(v.board[j] == -13 for _, j in v.actions)
        and v.actions[scores.index(max(scores))] in routes(v)
    )


def reference(search):
    # Never toggle flags on the actor shared by simultaneous games. Reuse
    # read-only weights, and retain the entire pre-engagement decision path.
    control = copy(search)
    control.engagement = None
    control.recheck_entry = False
    return control
