"""One controlled removal attempt. Never spend a bomb to override the reference."""

from dataclasses import dataclass

from junqi.envs.game import Action
from junqi.search.reclaim203 import TakeOnce, select


@dataclass(frozen=True)
class Trial:
    ply: int
    old: Action
    offered: Action
    rank: int

    @property
    def chosen(self):
        return self.old if self.rank == 10 else self.offered


class Reserve(TakeOnce):
    """Per game and side, including when we decline the only offer."""

    def __init__(self, base):
        super().__init__(base)
        self.trial = None

    def propose(self, v, old):
        if self.trial is not None:
            return None
        offered = select(v, old)
        if offered is None:
            return None
        self.trial = Trial(len(v.history) + 1, old, offered, v.board[offered[0]])
        if self.trial.chosen != old:
            return self.trial.chosen
