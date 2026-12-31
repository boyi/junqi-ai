"""Game and observation invariants of the offline 121 experiment."""

import json
from copy import deepcopy
from pathlib import Path
from random import Random

import numpy as np
import pytest
from junqi._engine import Game

from junqi.envs.game import bucket, deal, private_setup, reconstruct, replay
from junqi.formation_pool import ARMS, SPLITS, WEB, draw, mixture
from junqi.models.informed import COUNTS
from scripts import formation_arena as arena
from scripts import formation_eval as check
from scripts import formation_fit as fit
from scripts.check_draws import choose
from scripts.crossed_pairs import identity

ROOT = Path(__file__).parents[1]
POOL = json.loads((ROOT / "configs/formation121.json").read_text())
WEIGHTS = ROOT / "junqi/web/tactic061.pt"


def test_openings_and_mirror_partitions():
    rng = Random(83)
    seen = set()
    for split, valid in SPLITS.items():
        for arm in ARMS:
            for _ in range(10):
                a = draw(arm, split, rng)
                assert tuple(a.count(i) for i in range(1, 13)) == COUNTS[1:]
                assert bucket(a) in valid
                mirror = [x for i in range(0, 30, 5) for x in a[i : i + 5][::-1]]
                assert bucket(mirror) == bucket(a)
                assert identity(a) == identity(mirror) and identity(a) not in seen
                seen.add(identity(a))
                Game([-x for x in a[::-1]] + a, 0)
                k = a.index(12)
                assert sum(a[i] == 11 for i in (k - 5, k - 1, k + 1)) == 2 + (
                    arm[1] == "ring"
                )
                if arm[0] == "withdraw":
                    assert 1 not in a[:5]
                if arm[0] in ("post", "trap", "balanced"):
                    assert sum(a[i] >= 6 for i in (0, 4)) == 1
                if arm[0] == "trap" and arm[1] != "bomb":
                    assert a[5 if a[0] < 6 else 9] == 10


def test_web_generator_and_exclusive_sampling():
    for arm in WEB:
        for seed in range(10):
            assert (
                draw(arm, "dev", Random(seed)) == deal(Random(seed), "dev", arm[0])[30:]
            )
    seen = set()
    arena.sample(Random(3), WEB, "test", 1, seen)
    with pytest.raises(ValueError):
        arena.sample(Random(3), WEB, "test", 1, seen)
    assert len(mixture(POOL["p4"])) == 100
    with pytest.raises(ValueError):
        draw(("screen", "unknown"), "test", Random(1))


@pytest.mark.parametrize(
    "rows",
    [
        [],
        [["screen", "ring", 99]],
        [["x", "ring", 100]],
        [["post", "ring", 101]],
        [["post", "ring", 50], ["post", "ring", 50]],
        [["post", "ring", 100.0]],
        [["post", "ring", True], ["screen", "ring", 99]],
    ],
)
def test_weights_fail_closed(rows):
    with pytest.raises(ValueError):
        mixture(rows)


def test_held_out_book_and_rivals_do_not_change_when_adding_a_control():
    history, rivals, ours = check.scenarios(8, 8, POOL, "test")
    more = check.scenarios(8, 8, dict(POOL, other=[["post", "ring", 100]]), "test")
    assert more[1] == rivals
    for name in ours:
        assert more[0][name] == history[name] and more[2][name] == ours[name]
        assert all(bucket(x) < 8 for x in history[name])
        assert all(bucket(x) == 9 for x in rivals + ours[name])
        assert check.audit(history[name], ours[name])["exact"] <= 25
    with pytest.raises(ValueError):
        check.scenarios(1, 8, POOL, "train")
    with pytest.raises(ValueError):
        check.scenarios(1, 8, {"rule": POOL["p4"]}, "test")


def test_training_matrix_provenance_and_solver():
    _, _, armies = arena.scenarios(121, 2)
    vals = np.zeros((len(ARMS), len(arena.READERS), 2, 2))
    vals[3, 0] = 1
    vals[5] = 0.5
    data = {
        "arms": np.array(ARMS),
        "readers": np.array(arena.READERS),
        "seed": 121,
        "values": vals,
        "armies": np.array(armies),
    }
    pools = fit.candidates(data)
    assert pools["p0"] == [[*ARMS[5], 100]]
    assert all(len(mixture(rows)) == 100 for rows in pools.values())
    with pytest.raises(ValueError, match="original training"):
        fit.candidates(dict(data, seed=122))
    vals[1, 0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="scores"):
        fit.candidates(data)


def test_losses_count_defenders_and_do_not_touch_board():
    army = [10, -5, 1, -4, 10, -2]
    line = [[0, 0, 1, 3, -1, -1], [1, 3, 2, 1, -1, -1], [1, 5, 4, 3, -1, -1]]
    assert check.opening_losses(army, line) == (1, 2, 1)
    assert army == [10, -5, 1, -4, 10, -2]


@pytest.mark.skipif(not WEIGHTS.exists(), reason="optional 061 checkpoint")
def test_familiar_reader_sees_only_private_setup_and_public_history():
    history, rivals, ours = check.scenarios(101, 4, POOL, "test")
    arena.setup(WEIGHTS, history)
    reader = arena.players["p4"]
    # Swap every hidden enemy rank, keeping the reader's deployment and book fixed.
    alt = check.boards(ours["p4"], [rivals[0]] * 4)
    views = [reconstruct(private_setup(b, 1), 1, 1, []) for b in alt]
    assert len(set(views)) == 1
    assert len({choose(reader, v) for v in views}) == 1
    boards = check.boards(ours["p4"], rivals)
    normal = arena.play_batch(boards, "p4")
    flipped = arena.play_batch(boards, "p4", True)
    assert [a["first"] for a in normal] == [0, 1] * 4
    for a, b in zip(normal, flipped, strict=True):
        check.verify(a, b)
        changed = deepcopy(b)
        changed["events"][0][3] += 1
        with pytest.raises(ValueError):
            check.verify(a, changed)
        with pytest.raises(ValueError):
            replay(changed)
        with pytest.raises(ValueError):
            check.verify(a, dict(b, result=(2, "invalid")))


def defense_case():
    # Only coordinates from 4500121 group 0, p4 moving second. Let the referee
    # emit all outcomes. The 119+rescue line is used after ply 37.
    text = """F5G5 I1H2 E3E2 G3F3 E2F3 H3G3 E5G4 I5H4 D5H5 H4H5 C5H5 H5B5
    D2E2 B5C5 E2D3 C5C4 D3E4 C4C3 B3C2 G3F3 E4F5 C3D3 F5H5 D3E2 H5J5 K5J4
    J5K5 E2D1 E1D1 F3F4 K5J5 G2B4 J5G5 H2G2 G5G4 H1H2 F2K4 J4K4 G4G5 H2I3
    G5K5 I3J4 K5K4"""

    def cell(s):
        return 5 * (ord(s[0]) - 65) + int(s[1]) - 1

    _, rivals, ours = check.scenarios(4500121, 4, POOL, "test")
    return check.boards(ours["p4"], rivals)[0], [
        (cell(x), cell(x[2:])) for x in text.split()
    ]


def test_rescue_alternate_invaders_and_both_seats():
    from junqi.challenge119 import reverse
    from junqi.envs.game import rotate
    from scripts.formation_rescue import Trial, openings

    class NoFallback:
        actor = None

        def step(self, *args):
            pytest.fail("lost the relief plan")

    trial = Trial(NoFallback())
    original, moves = defense_case()
    expected = None
    for other in (16, 4, 7, 10):
        board = original.copy()
        board[16], board[other] = board[other], board[16]
        game = Game(board, 1)
        events = [game.step(m) for m in moves]
        if expected is None:
            expected = events
        assert expected == events
        assert [k for k, _ in openings(board, 1, events)] == [37]
        for seat in (0, 1):
            initial = [-x for x in board[::-1]] if seat else board
            own = private_setup(initial, seat)
            line = [list(reverse(e)) for e in events] if seat else events
            state = None
            for k in (37, 39, 41):
                move, state = trial.step(own, seat, 1 ^ seat, line[:k], state)
                assert move == rotate(moves[k], seat)
            assert state is None
        # Bomb is now in range even if the invader really was the commander.
        assert game.step((48, 53))[3] == 3


def test_cancel_watch_on_a_different_reply_or_an_undisclosed_flag():
    from dataclasses import replace

    from scripts.formation_rescue import continue_watch, rescue

    board, moves = defense_case()
    g = Game(board, 1)
    own = private_setup(board, 0)
    events = [g.step(m) for m in moves[:37]]
    v = reconstruct(own, 0, 1, events)
    _, watch = rescue(v)
    masked = tuple((*h[:5], -1, h[6]) for h in v.history)
    assert rescue(replace(v, history=masked)) is None
    events.append(g.step(moves[37]))
    foe = reconstruct(private_setup(board, 1), 1, 1, events)
    from junqi.envs.game import rotate

    other = next(rotate(m, 1) for m in foe.actions if rotate(m, 1)[0] != watch.attacker)
    events.append(g.step(other))
    assert continue_watch(reconstruct(own, 0, 1, events), watch) is None


def test_occupying_a_camp_first_can_spoil_the_defense():
    from scripts.formation_rescue import contested

    # 3085. I4 can take J4 before the I3 bomb. The distance to K4 alone
    # makes the transfer look feasible.
    b = [0] * 60
    b[43], b[42], b[53] = -13, 10, 2
    assert contested(b, 43, ((42, 48), (48, 53)))
    # 3655. H4 can reach J4 via I5 on its second move.
    b[43], b[42], b[38], b[46] = 0, 0, -13, 10
    assert contested(b, 38, ((46, 42), (42, 48), (48, 53)))
    # A stationary bomb already covering the gate needs no transit camp.
    assert not contested(b, 38, ((48, 53),))


def test_hidden_extremes_use_only_visible_constraints():
    from junqi.search.tree import Simulation
    from scripts.formation_twins121 import alternatives

    board, steps = defense_case()
    g = Game(board, 1)
    events = [g.step(m) for m in steps[:37]]
    v = reconstruct(private_setup(board, 0), 0, 1, events)
    panel = list(alternatives(v, 12104, 2))
    assert panel == list(alternatives(v, 12104, 2))
    assert [rank for rank, _ in panel] == [4, 4, 9, 9]
    assert len({identity([-x for x in b[:30][::-1]]) for _, b in panel}) == 4
    for rank, b in panel:
        assert b[16] == -rank
        assert bucket([-x for x in b[:30][::-1]]) == 9
        assert Simulation(b, v.history).decision() == v
    with pytest.raises(ValueError):
        list(alternatives(v, 12104, 0))
