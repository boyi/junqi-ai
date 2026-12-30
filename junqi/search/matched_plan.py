"""Independent, matched terminal probes on a protected quiet mine approach."""

from dataclasses import dataclass

import torch

from junqi.models.matched_value import (
    SEEDS,
    WIDTHS,
    scores,
    signals,
    summarize,
    validate,
)
from junqi.search.intent_plan import Decision, IntentSearch
from junqi.search.matched import armies, fast, gain


@dataclass(frozen=True)
class Comparison(Decision):
    panels: tuple
    estimates: dict

    def action(self, mode="086"):
        if mode in ("084", "085", "085L", "085G"):
            return super().action(mode)
        if mode not in WIDTHS and mode != "086M":
            raise ValueError("unknown comparison mode")
        stage = self.proposal.selected
        if self.warning or not stage:
            return None
        if mode == "086M":
            return (
                stage if gain([p for group in self.panels for p in group]) > 0 else None
            )
        # Replacements of a vetoed first route have no matched training labels.
        if stage != self.proposal.original:
            return stage
        return stage if min(self.estimates[mode]) > 0 else None


class MatchedSearch(IntentSearch):
    def __init__(self, payload, *, mode="086"):
        parent = dict(payload)
        self.matched_weights = validate(parent.pop("matched086", None))
        super().__init__(parent)
        if mode not in WIDTHS and mode != "086M":
            raise ValueError("invalid paired-return mode")
        self.mode = mode

    @torch.no_grad()
    def plan(self, actor, v, old, prior, prepared=None):
        d = super().plan(actor, v, old, prior, prepared)
        if d is None:
            return None
        prop = d.proposal
        panels = ()
        estimates = {}
        if prop.selected and not d.warning:
            stage = prop.selected
            panels = tuple(
                tuple(fast(actor, v, old, stage, armies(self, v, seed=seed)))
                for seed in SEEDS
            )
            x = (
                prop.features
                + d.forecast.features
                + signals(old, stage, d.forecast.branches)
                + summarize([p for group in panels for p in group])
            )
            estimates = scores(self.matched_weights, x)
        return Comparison(
            prop, d.forecast, d.probabilities, d.gain, d.warning, panels, estimates
        )
