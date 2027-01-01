"""When a chase is still only prospective, check the original threats after a rescue."""

from junqi.search import attack_cost, pursuit, pursuit_trap, response_cost


def cover(v, g, old, ranked):
    top = ranked[0]
    attack = attack_cost.contacts(g, old)
    forcing = pursuit_trap.traps(g, old)
    if not forcing:
        raise ValueError("expected a forcing pursuit")
    # A quiet reply may still create an officer threat with a theoretical exit.
    # Prefer denying every original chase outright, without having to find that exit.
    safe = {top}
    if len(ranked) > 1:
        safe.update(pursuit.screen(v, top, ranked[1:]))
    clear = [
        m
        for m in ranked
        if m in safe and not forcing & pursuit_trap.traps(g, m, pressures=True)
    ]
    if clear:
        return next(
            (a for a in clear if attack <= attack_cost.contacts(g, a)), clear[0]
        )
    return attack_cost.select(v, g, old, ranked)


class Player(response_cost.Player):
    def choose(self, v, g, old, ranked):
        if attack_cost.at_stake(g, old):
            return super().choose(v, g, old, ranked)
        return cover(v, g, old, ranked)
