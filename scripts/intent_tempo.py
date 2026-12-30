"""Offline timing diagnostic. Never used when making an 085 decision."""

from junqi.models.matched_value import signals
from junqi.search.intent import NAMES


def detour(old, stage, branches):
    """Mass of immediate quiet returns or redundant two-leg trips by the same piece."""
    return signals(old, stage, branches)[0]


def would_retain(old, stage, forecast):
    return (
        detour(old, stage, forecast.branches) > forecast.features[NAMES.index("follow")]
    )
