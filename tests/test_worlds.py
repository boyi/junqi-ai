from random import Random
import pytest
from junqi.envs.game import View
from junqi.training.games import Table, play
from scripts.scale_play import half
from scripts.worlds import candidate, positions, worlds, vector
from scripts.world_audit import check
from scripts.world_eval import summarize


@pytest.mark.parametrize(
    "rank,dest,kind",
    [(1, 25, "engineer"), (8, 25, "officer"), (2, 25, "probe"), (2, 1, "flag"), (10, 25, None)],
)
def test_routes(rank, dest, kind):
    b = [0] * 60
    b[30], b[31], b[dest] = rank, 2, -13
    v = View(tuple(b), (False,) * 60, 0, ((30, dest), (31, 36)))
    assert candidate(v, [1, 0]) is None
    pair = candidate(v, [0.7, 0.3])
    if kind is None:
        assert pair is None
    else:
        assert pair == (kind, [0, 1])
        assert len(vector(v, [0.7, 0.3], *pair)) == 41


def test_worlds_preserve_both_private_views():
    rng = Random(99)
    a, b = [half(rng, "train", "advanced") for _ in range(2)]
    t = Table(1, [-x for x in b[::-1]] + a, 0, ("rule", "rule"))
    play([t], {}, rng)
    sides = set()
    for _, ply, v, real in positions(t.record()):
        sides.add(ply % 2)
        samples = [s for s in worlds(v, [[1] * 12] * 60, rng) if s != real]
        assert len(samples) >= 2
        check(v, [real, *samples[:2]], real)
        with pytest.raises(ValueError, match="repeated"):
            check(v, [real, samples[0], samples[0]], real)
    assert sides == {0, 1}


def test_nontrain_rejected():
    b = half(Random(42), "test", "advanced")
    with pytest.raises(ValueError, match="training games"):
        list(positions({"initial": [-x for x in b[::-1]] + b}))


def test_joint_blocks_are_paired():
    data = {
        (opp, role): [value] * 32
        for opp in "ab"
        for role, value in (("control", 0), ("single", 0.5), ("multi", int(opp == "a")))
    }
    result = summarize([(data, [])] * 2, 77)
    assert result["ab"]["multi-single"]["score"] == 0
    assert result["ab"]["multi-control"]["interval"] == [0.5, 0.5]


def test_calibration_counts_and_ties():
    import torch
    from scripts.world_calibrate import threshold

    scores = torch.tensor([0.04, 0.01, 0.03, -0.01])
    assert threshold(scores, 2) == pytest.approx(0.02)
    with pytest.raises(ValueError, match="tied"):
        threshold(torch.tensor([0.1, 0.1]), 1)
