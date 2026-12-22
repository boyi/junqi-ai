"""Possible identities derived strictly from past public evidence, own view at bottom."""

from junqi.envs.game import CAMPS


def possibilities(history):
    enemy = {}
    for cell in range(30):
        if cell in CAMPS:
            continue
        options = set(range(1, 10))
        if cell < 25:
            options.add(10)
        if cell < 10:
            options.add(11)
        if cell in (1, 3):
            options.add(12)
        enemy[cell] = options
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
            enemy[j] &= allowed
        elif outcome:
            enemy.pop(j)
        if revealed >= 0:
            enemy[revealed] = {12}
            for k in enemy:
                if k != revealed:
                    enemy[k].discard(12)
        flags = [k for k, ranks in enemy.items() if 12 in ranks]
        if len(flags) == 1:
            enemy[flags[0]] = {12}
    return {i: sorted(ranks) for i, ranks in enemy.items()}
