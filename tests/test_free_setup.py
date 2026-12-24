from random import Random
import torch
import pytest
from junqi._engine import Game
from junqi.envs.game import Memory, bucket, private_setup
from junqi.search.evidence import Evidence
from junqi.training.storage import records
from junqi.models.policy import encode
from scripts.bomb_policy import Reserve, Track, student
from scripts.free_setup import Setup, ORDER, sequence
from scripts.joint_play import Joint, Opening
from scripts.setup_probe import matched
from scripts.train_setup import train


def test_masked_generation_and_training_agree():
    torch.set_num_threads(1)
    torch.manual_seed(42)
    model = Setup()
    for split, valid in (("train", range(8)), ("test", [9])):
        seq, halves = model.sample(40, split)
        logits = model(seq)
        assert torch.isfinite(logits.gather(2, seq[:, :, None])).all()
        assert torch.isfinite(logits[0, 0]).nonzero().flatten().tolist() == [26, 28]
        for h in halves:
            Game([-x for x in h[::-1]] + h, 0)
            assert bucket(h) in valid
            assert [h[i] for i in sequence(h, Random(2))] == ORDER
    with pytest.raises(ValueError):
        model.sample(0, "train")


def test_matched_boards_have_one_change_and_stay_held_out():
    rng = Random(17)
    for _ in range(20):
        base, engineer, bomb = matched(rng)
        assert engineer_count(engineer) == 1 and engineer_count(base) == 2
        assert bomb[5:10].count(10) == 1 and base[5:10].count(10) == 2
        for h in (engineer, bomb):
            assert bucket(h) == bucket(base) == 9
            assert sum(x != y for x, y in zip(h, base)) == 2
            Game([-x for x in base[::-1]] + h, 0)


def engineer_count(h):
    return h[:5].count(1)


def test_hidden_enemy_cannot_change_action(tmp_path):
    torch.manual_seed(3)
    a, b, c = matched(Random(11))
    path = tmp_path / "rank.pt"
    torch.save(dict(rank=Track().state_dict(), head=student().state_dict()), path)
    search = Reserve(path, "both")
    actor = Joint()
    decisions = []
    for h in (a, b, c):
        board = [-x for x in h[::-1]] + a
        v = Memory(private_setup(board, 0), 0, 0).decision()
        x = encode([v], informed=True)
        prior = actor(x).softmax(1)[0].tolist()
        decisions.append(search.refine(actor, v, prior))
        e = Evidence(v.history)
        masks = torch.tensor(e.features())
        probs = search.rank(masks).softmax(-1)
        assert (probs[masks[:, 4:] == 0] == 0).all()
    assert decisions[0] == decisions[1] == decisions[2]


def test_online_step_has_finite_gradients_and_balanced_games(tmp_path):
    base = tmp_path / "base.pt"
    init = tmp_path / "start.pt"
    torch.save(dict(actor=Joint().state_dict(), opening=Opening().state_dict()), base)
    torch.save(Setup().state_dict(), init)
    train(base, init, tmp_path / "run", steps=1)
    weights = torch.load(tmp_path / "run/1.pt", weights_only=True)
    assert all(t.isfinite().all() for t in weights.values())
    games = list(records(tmp_path / "run/games.jsonl"))
    assert len(games) == 32
    for role in ("memory", "fixed"):
        for side in (0, 1):
            assert sum(r["players"][1] == role and r["first"] == side for r in games) == 8
