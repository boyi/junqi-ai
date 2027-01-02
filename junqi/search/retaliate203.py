"""Record the first 191 officer capture offering a plausible immediate reply."""

import torch

from junqi.models.retaliation203 import describe, eligible
from junqi.search import officer_contact
from junqi.search.paired_reply import check
from junqi.search.rescue import Defence

MIN_EXPOSURE = 0.20
THRESHOLD = 0.25


class Player(officer_contact.Player):
    @staticmethod
    @torch.no_grad()
    def propose(actor, v, m):
        check(v)
        if not eligible(v, m) or v.quiet >= 24:
            return
        d = Defence(v)
        if d.guard.danger or d.guard.forced or d.guard.probes:
            return
        x = describe(actor.search, v, m)
        if x[0] < MIN_EXPOSURE:
            return
        quiet = officer_contact.relocate(actor, v, m, d)
        if quiet is not None:
            return officer_contact.Option(m, quiet, x)
