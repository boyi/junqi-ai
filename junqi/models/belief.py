"""Possible identities derived strictly from past public evidence, own view at bottom."""

from junqi.envs.game import CAMPS


def initial_options(cell):
    options = set(range(1, 10))
    if cell < 25:
        options.add(10)
    if cell < 10:
        options.add(11)
    if cell in (1, 3):
        options.add(12)
    return frozenset(options)


INITIAL = {cell: initial_options(cell) for cell in range(30) if cell not in CAMPS}


def possibilities(history):
    enemy = INITIAL.copy()
    commander_dead = False
    for away, i, j, outcome, own, _, revealed in history:
        if away:
            options = enemy.pop(i) - {11, 12}
            dy, dx = abs(i // 5 - j // 5), abs(i % 5 - j % 5)
            if dx and dy and max(dx, dy) > 1:
                options &= {1}  # Turned a corner on the railway.
            if outcome == 1:
                options &= {1} if own == 11 else set(range(own + 1, 10))
            if outcome in (0, 1, 4):
                enemy[j] = options
        elif outcome == 2:
            allowed = set(range(own + 1, 10))
            if own != 1:
                allowed.add(11)
            enemy[j] = enemy[j] & allowed
        elif outcome:
            enemy.pop(j)
            if outcome == 4 and 4 - j in enemy:
                enemy[4 - j] = enemy[4 - j] - {12}
        if revealed >= 0:
            commander_dead = True
            enemy[revealed] = {12}
            other = 4 - revealed
            if other in enemy:
                enemy[other] = enemy[other] - {12}
    # The flag is immobile. A failed attack on one HQ rules it out too.
    flags = [k for k in (1, 3) if 12 in enemy.get(k, ())]
    if len(flags) == 1:
        enemy[flags[0]] = {12}
    if commander_dead or any(opts == {9} for opts in enemy.values()):
        for k, opts in enemy.items():
            if commander_dead or opts != {9}:
                enemy[k] = opts - {9}
    return {i: sorted(ranks) for i, ranks in enemy.items()}
