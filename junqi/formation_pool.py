"""Offline deployment families. Generate only the owner's canonical half."""

from itertools import product
from random import Random

from junqi._engine import formation
from junqi.envs.game import arrange, bucket

FRONTS = (
    "screen",
    "reserve",
    "shuffle",
    "withdraw",
    "wing",
    "screen_one",
    "post",
    "balanced",
    "trap",
)
REARS = ("ring", "mirror", "loose", "edge", "bomb")
ARMS = tuple(product(FRONTS, REARS))
SPLITS = {"train": range(8), "dev": (8,), "test": (9,)}
WEB = (("screen", "ring"), ("reserve", "ring"))


def rearrange(half, arm, rng):
    """Apply the opening edits before allocating final data partitions."""
    front, rear = arm
    if arm not in ARMS:
        raise ValueError("unknown formation arm")
    deep = front in ("reserve", "shuffle", "withdraw", "wing")
    arrange(half, "reserve" if deep else "screen", rng)
    if front in ("screen_one", "balanced"):
        i = rng.choice([1, 3])
        j = rng.choice([t for t in range(10, 25) if 2 <= half[t] <= 7])
        half[i], half[j] = half[j], half[i]
    if front in ("post", "balanced", "trap"):
        # Keep a low officer on one wing and vary which crossing is defended.
        i = rng.choice([0, 4])
        pool = [t for t in range(5, 25) if 6 <= half[t] <= 9]
        if pool:
            j = rng.choice(pool)
            half[i], half[j] = half[j], half[i]
        if front == "trap":
            # Place a bomb on a randomly chosen approach under a low officer.
            corner = 4 - i
            if half[corner + 5] != 10:
                backup = half.index(10, 5, 10)
                half[backup], half[corner + 5] = half[corner + 5], half[backup]
    if front in ("shuffle", "wing"):
        half[:5] = rng.sample(half[:5], 5)
    if front == "withdraw":
        i = half.index(1, 0, 5)
        j = rng.choice([t for t in range(10, 25) if 2 <= half[t] <= 7])
        half[i], half[j] = half[j], half[i]
    if front == "wing":
        i = rng.choice([0, 4])
        pool = [t for t in range(5, 25) if 6 <= half[t] <= 9]
        if pool:
            j = rng.choice(pool)
            half[i], half[j] = half[j], half[i]

    flag = half.index(12)
    if rear == "mirror":
        i, j = flag - 5, 54 - flag - 5
        half[i], half[j] = half[j], half[i]
    elif rear in ("edge", "bomb"):
        edge = 25 if flag == 26 else 29
        dst = rng.choice([t for t in range(20, 25) if half[t] != 11])
        if rear == "bomb":
            spare = max(t for t, rank in enumerate(half) if rank == 10)
            if spare == dst:
                half[edge], half[dst] = half[dst], half[edge]
            else:
                half[edge], half[dst], half[spare] = half[spare], half[edge], half[dst]
        else:
            half[edge], half[dst] = half[dst], half[edge]
    elif rear == "loose":
        i = rng.choice([flag - 1, flag + 1, flag - 5])
        j = rng.choice(
            [t for t in range(20, 30) if t not in (26, 28) and half[t] != 11]
        )
        half[i], half[j] = half[j], half[i]


def draw(arm, split, rng: Random):
    if arm not in ARMS and arm not in ("random", "advanced"):
        raise ValueError("unknown family")
    while True:
        half = formation(rng.getrandbits(64), 0)[30:]
        if isinstance(arm, str):
            arrange(half, arm, rng)
        else:
            rearrange(half, arm, rng)
        if bucket(half) in SPLITS[split]:
            return half


def mixture(rows):
    """Expand integer percentages, with no silent default or renormalization."""
    result = []
    for front, rear, n in rows:
        arm = front, rear
        if arm not in ARMS or arm in result or type(n) is not int or not 1 <= n <= 100:
            raise ValueError("invalid formation weight")
        result.extend([arm] * n)
    if len(result) != 100:
        raise ValueError("weights must sum to 100")
    return tuple(result)
