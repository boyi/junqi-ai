from random import Random

import pytest
import torch

from junqi.agents.inference import probabilities
from junqi.envs.game import Memory, bucket, private_setup, replay
from junqi.models.policy import encode
from junqi.training.games import Table
from junqi.training.storage import records
from scripts.eval_joint_play import select
from scripts.joint_play import Joint, Opening, candidates, labels, train


def test_selection_and_play_are_private():
    torch.manual_seed(11)
    torch.set_num_threads(1)
    rng = Random(7)
    pool = candidates(rng, "test")
    assert all(bucket(h) == 9 for h in pool)
    own = select([pool], Opening(), [0.4])[0]
    actor = Joint()
    for side in (0, 1):
        boards = [[-r for r in half[::-1]] + own for half in pool[:2]]
        if side:
            boards = [[-r for r in b[::-1]] for b in boards]
        views = [Memory(private_setup(board, side), side, side).decision() for board in boards]
        assert boards[0] != boards[1] and views[0] == views[1]
        assert probabilities(actor, views[0]) == probabilities(actor, views[1])
        logits = actor.ranks(encode(views, informed=True))
        assert torch.equal(logits[0], logits[1])
        assert all(x == -13 or x >= 0 for x in views[0].board)
    with pytest.raises(ValueError, match="unfinished"):
        next(labels(Table(1, boards[0], 0, ("current", "current"))))


def test_one_training_step_and_labels(tmp_path):
    out = tmp_path / "run"
    train(out, 1, 71)
    checkpoint = torch.load(out / "1.pt", weights_only=True)
    torch.manual_seed(71)
    actor = Joint()
    # Restore the same initialization sequence as train.
    from junqi.models.policy import Critic

    Critic()
    opening = Opening()
    for key in ("rank_head.2.weight", "head.4.weight"):
        assert not torch.equal(actor.state_dict()[key], checkpoint["actor"][key])
    assert not torch.equal(opening.net[0].weight, checkpoint["opening"]["net.0.weight"])
    games = list(records(out / "games.jsonl"))
    assert len(games) == 32
    for rec in games:
        replay(rec)
        b = rec["initial"]
        assert max(bucket(b[30:]), bucket([-r for r in b[:30][::-1]])) < 8
        table = Table(
            rec["game"], b, rec["first"], rec["players"], rec["events"], result=rec["result"]
        )
        targets = list(labels(table))
        for ply in (0, 1, len(targets) - 1):
            board = replay(rec, ply).get_global_state()[0]
            side = rec["events"][ply][0]
            if side:
                board = [-x for x in board[::-1]]
            assert targets[ply] == [-x - 1 if x < 0 else -100 for x in board]


def test_ablation_uses_paired_differences_and_history_blocks():
    from scripts.eval_joint_play import summarize

    identical = [0.0] * 32 + [1.0] * 32
    scores = dict.fromkeys(
        (
            "full",
            "screen",
            "uniform",
            "no_rank",
            "no_play",
            "base",
            "aware",
            "aware_base",
            "aware_screen",
        ),
        identical,
    )
    summary = summarize(scores, 123)
    assert summary["full-base"]["interval"] == [0, 0]
    assert summary["full"]["interval"] == [0, 1]
