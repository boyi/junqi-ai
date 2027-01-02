"""Count compatible starting armies, including the ranks of fallen pieces."""

from functools import lru_cache

from junqi.models.informed import COUNTS
from junqi.search.evidence import Evidence
from junqi.search.paired_reply import check
from junqi.search.sampling import opening, supported
from junqi.search.tree import Simulation


def take(stock, rank):
    if stock[rank] <= 0:
        raise ValueError("rank already spent")
    return stock[:rank] + (stock[rank] - 1,) + stock[rank + 1 :]


class Census:
    """Project the uniform distribution over legal assignments onto selected cells.

    The weights model inventory, not how likely either player was to choose
    these moves. Each assignment to starting squares is counted just once.
    """

    def __init__(self, v, cells):
        check(v)
        self.view = v
        self.cells = tuple(cells)
        if len(self.cells) > 2:
            raise ValueError("project onto at most two cells")
        e = Evidence(v.history)
        allowed = supported(e)
        if (
            len(set(self.cells)) != len(self.cells)
            or not set(self.cells) <= allowed.keys()
        ):
            raise ValueError("expected distinct enemy cells")
        self.origins = tuple(e.at[i] for i in self.cells)
        self.free = tuple(
            sorted(
                e.options.keys() - set(self.origins),
                key=lambda t: (len(e.options[t]), t),
            )
        )
        self.opts = {t: tuple(sorted(rs)) for t, rs in e.options.items()}
        self.targets = tuple(tuple(sorted(allowed[i])) for i in self.cells)
        choices = tuple(self.opts[t] for t in self.free)

        @lru_cache(None)
        def ways(stock):
            if not any(stock):
                return 1
            options = choices[len(choices) - sum(stock)]
            return sum(ways(take(stock, r)) for r in options if stock[r])

        self.ways = ways
        self.counts = {}

        def collect(key, stock):
            if len(key) == len(self.targets):
                count = ways(stock)
                if count:
                    self.counts[key] = count
                return
            for rank in self.targets[len(key)]:
                if stock[rank]:
                    collect((*key, rank), take(stock, rank))

        collect((), COUNTS)
        self.total = sum(self.counts.values())
        if not self.total:
            raise ValueError("empty public information set")

    def army(self, key, index):
        """Unrank a full assignment in a cell stratum, for the referee only."""
        if key not in self.counts or not 0 <= index < self.counts[key]:
            raise ValueError("missing assignment")
        b = opening(self.view)
        stock = COUNTS
        for t, rank in zip(self.origins, key, strict=True):
            b[t] = -rank
            stock = take(stock, rank)
        for t in self.free:
            for rank in self.opts[t]:
                if not stock[rank]:
                    continue
                rem = take(stock, rank)
                n = self.ways(rem)
                if index < n:
                    b[t] = -rank
                    stock = rem
                    break
                index -= n
            else:
                raise ValueError("incomplete assignment")
        sim = Simulation(b, self.view.history)
        if sim.game.is_terminal() or sim.decision() != self.view:
            raise ValueError("different information set")
        return b
