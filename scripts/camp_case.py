"""175 game 161. Require the first move only, then let both players plan."""

import torch

from junqi.envs.game import private_setup, reconstruct
from junqi.search import advance140, forward_camp
from scripts import reexposure_games as games
from scripts import reexposure_match as match
from scripts import tempo_file
from scripts.early_resolve import Start
from scripts.forward_camp import trace


@torch.no_grad()
def check():
    b = next(b for _, i, b, f in games.jobs(games.DISTILL) if i == 161 and not f)
    base = games.ev.web.player
    own = private_setup(b, 0)
    h = tempo_file.H
    v = reconstruct(own, 0, 0, h)
    inputs = list(match.test_views(v, 0, h))
    if len(inputs) != 2:
        raise ValueError("missing seat")
    for k, player in enumerate((base, forward_camp.Player(base))):
        m = tempo_file.MOVES[k]
        expected = (m, advance140.State())
        if player.step(own, 0, 0, h) != expected:
            raise ValueError("different recommendation")
        match.verify_choice(player, inputs, None, expected)

        def pair(player=player):
            return Start(player, [], (34, 29)), base

        line, y, *_ = games.verified(b, 0, pair)
        if line[:6] != h or line[6][:3] != [0, *m]:
            raise ValueError("wrong conditional decision")
        print(m, y, trace(b, 0, line, 6, 39), line[7:10])


if __name__ == "__main__":
    games.ev.web.setup()
    check()
