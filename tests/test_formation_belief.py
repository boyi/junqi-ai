from random import Random
import torch
from junqi.search.evidence import Evidence, ORIGINS
from junqi.search.tree import Simulation
from junqi.training.games import Table, play
from junqi.training.branches import decision
from scripts.formation_belief import SLOTS, pattern, inputs, Belief
from scripts.formation_rollout import restrict, draw
from scripts.formation_audit import rates
from scripts.scale_play import half


def test_joint_constraints_and_rates():
    choices = {t: [(rank, 1.0) for rank in (1, 2, 10)] for t in ORIGINS}
    for code in range(32):
        c = restrict(choices, code)
        for k, (t, r) in enumerate(SLOTS):
            assert all((a == r) == bool(code & (1 << k)) for a, _ in c[t])
    choices[26] = [(2, 1.0)]
    assert restrict(choices, 1) is None
    assert rates([3, 12, 15, 0]) == dict(engineer=0.5, bombs=0.5)


def test_rank_mask_and_context():
    e = Evidence(())
    x = torch.tensor([inputs(e, [[0] * 12 for _ in ORIGINS])])
    rank, shape = Belief()(x)
    assert shape.shape == (1, 32)
    assert (rank.softmax(-1)[x[:, :, :12] == 0] == 0).all()
    assert torch.isfinite(rank.logsumexp(-1)).all()


def test_draw_uses_only_public_prefix_and_own_ranks():
    rng = Random(33)
    a, b = [half(rng, "train", "advanced") for _ in range(2)]
    t = Table(1, [-x for x in b[::-1]] + a, 1, ("rule", "rule"))
    play([t], {}, rng)
    for ply in (0, 1, min(10, len(t.events) - 1)):
        v = decision(t.record(), ply)
        weights = [[1] * 12 for _ in ORIGINS]
        samples = list(draw(v, weights, [1] * 32, Random(1)))
        assert len(samples) > 1
        assert len(set(map(tuple, samples))) == len(samples)
        for board in samples:
            assert Simulation(board, v.history).decision() == v
            assert pattern(board) < 32
            assert board[30:] == (a if t.events[ply][0] == 0 else b)
