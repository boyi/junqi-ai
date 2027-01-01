"""Check the second quiet substitute as well as the first one."""

from junqi.search import tempo_cover


class Player(tempo_cover.Player):
    def retry(self, watch, v, m):
        move = super().retry(watch, v, m)
        if move is None:
            return None
        return None if tempo_cover.hazards(v, move) else move
