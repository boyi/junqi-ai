"""Offline timing diagnostic. Never used when making an 085 decision."""

from math import fsum

from junqi.search.intent import NAMES


def detour(old, stage, branches):
    """Mass of immediate quiet returns or redundant two-leg trips by the same piece."""
    src, via = stage
    destinations = {src}
    if src == old[0]:
        destinations.add(old[1])
    # Both the vacated square and the original quiet destination were empty
    # after staging. If the opponent just arrived there this is a capture.
    return fsum(
        mass
        for event, mass, (i, j) in branches
        if i == via and j in destinations and j != event[2]
    )


def would_retain(old, stage, forecast):
    return (
        detour(old, stage, forecast.branches) > forecast.features[NAMES.index("follow")]
    )
