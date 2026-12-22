"""Public transcripts, private memories and coordinates. No enemy ranks in View."""

from dataclasses import dataclass
from random import Random
from zlib import crc32

RULES = "junqi-2p-dark-v1"
BOARD = "board-v1"
CAMPS = {11, 13, 17, 21, 23, 36, 38, 42, 46, 48}
BASES = {1, 3, 56, 58}
PIECES = "空 工兵 排长 连长 营长 团长 旅长 师长 军长 司令 炸弹 地雷 军旗 暗子".split()
Action = tuple[int, int]


def rotate(action: Action, side: int) -> Action:
    return (59 - action[0], 59 - action[1]) if side else tuple(action)


def bucket(half):
    """A formation and its horizontal mirror always belong to the same split."""
    mirrored = sum((half[i : i + 5][::-1] for i in range(0, 30, 5)), [])
    return crc32(bytes(min(half, mirrored))) % 10


LAYOUTS = ("random", "fortress", "advanced")


def arrange(half, layout, rng):
    """Rearrange only the owner's 30 cells, in canonical orientation."""
    if layout not in LAYOUTS:
        raise ValueError("unknown formation")
    if layout == "random":
        return
    flag = half.index(12)
    guards = (flag - 5, flag - 1, flag + 1)
    spare = [i for i, rank in enumerate(half) if rank == 11 and i not in guards]
    for i in guards:
        if half[i] != 11:
            j = spare.pop()
            half[i], half[j] = half[j], half[i]
    if layout == "fortress":
        return

    # Place bombs first. A later front-row swap can never bring a bomb forward.
    fixed = set()

    def place(i, rank):
        if half[i] != rank:
            src = rng.choice([j for j, r in enumerate(half) if r == rank and j not in fixed])
            half[i], half[src] = half[src], half[i]
        fixed.add(i)

    place(rng.choice([5, 5, 5, 10]), 10)
    place(rng.choice([9, 9, 9, 14]), 10)
    front = [9, 8, rng.choice([6, 7, 7]), 1, 1]
    rng.shuffle(front)
    if rng.random() < 0.8:
        front = sorted(front, key=lambda r: r == 1)
    for i, rank in zip((0, 2, 4, 1, 3), front):
        place(i, rank)


def deal(rng: Random, split: str, red="random", black="random"):
    from junqi._engine import formation

    ranges = {"train": range(8), "dev": [8], "test": [9]}
    halves = []
    for layout in (red, black):
        while True:
            half = formation(rng.getrandbits(64), 0)[30:]
            arrange(half, layout, rng)
            # Split only after the transformation, including the mirrored layout.
            if bucket(half) in ranges[split]:
                halves.append(half)
                break
    return [-x for x in reversed(halves[1])] + halves[0]


def private_setup(board, side):
    """Own ranks only, in absolute cell order, including zeros."""
    return [max(0, x if side == 0 else -x) for x in board]


@dataclass(frozen=True)
class View:
    # Canonical: own ranks positive at bottom, -13 unknown, -12 exposed flag.
    board: tuple[int, ...]
    moved: tuple[bool, ...]
    quiet: int
    actions: tuple[Action, ...]
    history: tuple[tuple[int, ...], ...] = ()


def view(side, obs, actions, history=()):
    board, moved, quiet = obs
    if side:
        board, moved = board[::-1], moved[::-1]
        actions = sorted(rotate(a, side) for a in actions)
    return View(tuple(board), tuple(moved), quiet, tuple(actions), tuple(history))


class Memory:
    """Incremental reconstruction from a private setup and public events alone."""

    def __init__(self, own, side, first):
        if side not in (0, 1) or first not in (0, 1) or len(own) != 60:
            raise ValueError("invalid setup")
        self.side, self.turn = side, first
        self.board = list(own)
        for i in range(60):
            if (i < 30) != bool(side) and i not in CAMPS:
                self.board[i] = -13
        self.moved = [False] * 60
        self.quiet = 0
        self.history = []
        self.ended = False

    def push(self, event):
        p, i, j, outcome, red, black = event
        if p != self.turn or self.ended:
            raise ValueError("out-of-turn event")
        a = self.board[i]
        own = a if p == self.side else self.board[j]
        flags = (red, black) if not self.side else (black, red)
        self.history.append(
            (
                int(p != self.side),
                *rotate((i, j), self.side),
                outcome,
                own,
                *(59 - k if self.side and k >= 0 else k for k in flags),
            )
        )
        self.board[i], self.moved[i] = 0, False
        if outcome == 3:
            self.board[j], self.moved[j] = 0, False
        elif outcome != 2:
            self.board[j], self.moved[j] = a, True
        if flags[1] >= 0:
            self.board[flags[1]] = -12
        self.quiet = 0 if outcome else self.quiet + 1
        self.turn = 1 - p
        self.ended = outcome == 4 or self.quiet >= 70

    def decision(self):
        from junqi._engine import moves

        if self.turn != self.side or self.ended:
            raise ValueError("no decision for this player")
        # Only own ranks are needed to generate legal moves.
        canonical = self.board[::-1] if self.side else self.board
        return View(
            tuple(canonical),
            tuple(self.moved[::-1] if self.side else self.moved),
            self.quiet,
            tuple(moves(canonical, 0)),
            tuple(self.history),
        )


def reconstruct(own, side, first, events):
    memory = Memory(own, side, first)
    for event in events:
        memory.push(event)
    return memory.decision()


def replay(record, stop=None):
    from junqi._engine import Game

    if (record["rules"], record["board"]) != (RULES, BOARD):
        raise ValueError("incompatible replay")
    game = Game(record["initial"], record["first"])
    for event in record["events"][:stop]:
        if game.step(tuple(event[1:3])) != list(event):
            raise ValueError("event mismatch")
    if stop is None and list(game.result() or ()) != list(record["result"]):
        raise ValueError("terminal mismatch")
    return game
