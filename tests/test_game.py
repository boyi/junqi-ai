import random
import pytest
from junqi._engine import Game, Batch, formation, moves
from junqi.envs.game import Memory, private_setup, view


def enumerate_moves(board):
    # Independent edge list, plain Python path search, no engine constants.
    roads, rails = [set() for _ in board], [set() for _ in board]
    camps = {11, 13, 17, 21, 23, 36, 38, 42, 46, 48}

    def chain(points, network):
        for a, b in zip(points, points[1:]):
            network[a].add(b)
            network[b].add(a)

    for y in range(12):
        chain(range(5 * y, 5 * y + 5), roads)
    for x in range(5):
        chain(range(x, 30, 5), roads)
        chain(range(x + 30, 60, 5), roads)
    for x in (0, 2, 4):
        chain([25 + x, 30 + x], roads)
    for c in camps:
        for d in (-6, -4, 4, 6):
            chain([c, c + d], roads)
    for y in (1, 5, 6, 10):
        chain(range(5 * y, 5 * y + 5), rails)
    for x in (0, 4):
        chain(range(5 + x, 55, 5), rails)
    chain([27, 32], rails)
    result = set()
    for src, rank in enumerate(board):
        if not 1 <= rank <= 10 or src in (1, 3, 56, 58):
            continue
        dest = roads[src].copy()
        visited = {src}
        stack = [src]
        while stack:
            i = stack.pop()
            for j in rails[i] - visited:
                if rank != 1 and j // 5 != src // 5 and j % 5 != src % 5:
                    continue
                dest.add(j)
                visited.add(j)
                if not board[j]:
                    stack.append(j)
        for j in dest:
            if not board[j] or (board[j] < 0 and j not in camps):
                result.add((src, j))
    return sorted(result)


def test_match_independent_enumerator():
    rng = random.Random(30)
    for _ in range(500):
        b = rng.choices([0, 1, 7, 10, 11, 12, -8], [30, 3, 3, 1, 1, 1, 8], k=60)
        assert moves(b, 0) == enumerate_moves(b)
        assert moves(b, 0) == sorted((59 - i, 59 - j) for i, j in moves([-t for t in b[::-1]], 1))


def test_roads_and_rail():
    b = [0] * 60
    b[26] = b[27] = b[7] = 3
    assert (26, 31) not in moves(b, 0)
    assert (27, 32) in moves(b, 0)
    assert (7, 25) not in moves(b, 0)
    b[26] = b[27] = 0
    b[7] = 1
    assert (7, 25) in moves(b, 0)
    b[5] = 2
    assert (7, 25) in moves(b, 0)
    b[9] = 2
    assert (7, 25) not in moves(b, 0)
    b[11] = -1
    assert (7, 11) not in moves(b, 0)


def test_reveal_and_capture():
    b = [0] * 60
    b[56], b[30], b[25], b[51] = 12, 9, -10, -10
    game = Game.position(b, 0)
    before = game.get_observation(1)
    assert game.step((30, 25)) == [0, 30, 25, 3, 56, -1]
    assert before[0][56] == -13 and game.get_observation(1)[0][56] == -12
    assert game.step((51, 56))[3] == 4
    assert game.get_rewards() == [-1, 1] and game.get_legal_actions() == []
    with pytest.raises(ValueError):
        game.step((56, 57))
    b[25], b[1] = -9, -12
    assert Game.position(b, 0).step((30, 25))[4:] == [56, 1]


def test_batch_transaction_and_formation():
    b = formation(1, 2)
    g = Batch([(b, 0), (b, 1)])
    before = g.decisions([0, 1])
    with pytest.raises(ValueError):
        g.step([(0, (30, 25)), (1, (25, 25))])
    assert g.decisions([0, 1]) == before
    b[11], b[12] = b[12], 0
    with pytest.raises(ValueError):
        Game(b)


def test_complete_public_reconstruction():
    rng = random.Random(12)
    for seed in range(10):
        b, p = formation(seed, seed + 10), seed % 2
        game = Game(b, p)
        memories = [Memory(private_setup(b, s), s, p) for s in range(2)]
        while not game.is_terminal():
            s = game.current_player()
            v = view(s, game.get_observation(s), game.get_legal_actions(), memories[s].history)
            assert v == memories[s].decision()
            event = game.step(rng.choice(game.get_legal_actions()))
            for m in memories:
                m.push(event)
        assert sum(game.get_rewards()) == 0


def test_quiet_draw_and_battle_reset():
    b = [0] * 60
    b[7], b[52] = -1, 1
    g = Game.position(b, 0)
    cycle = [(52, 53), (7, 8), (53, 52), (8, 7)]
    for i in range(70):
        assert not g.is_terminal()
        g.step(cycle[i % 4])
    assert g.result() == (2, "quiet") and g.get_rewards() == [0, 0]
    b[51] = -11
    g = Game.position(b, 0)
    for i in range(68):
        g.step(cycle[i % 4])
    assert g.step((52, 51))[3] == 1
    assert g.get_observation(0)[2] == 0 and not g.is_terminal()
