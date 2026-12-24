from collections import Counter
from random import Random

import pytest
import torch

from junqi._engine import Game
from junqi.agents.inference import probabilities
from junqi.envs.game import Memory, bucket, private_setup
from junqi.training.storage import records
from scripts.joint_play import Joint, Opening
from scripts.scale_eval import Proof, report
from scripts.scale_play import half, lineup, pool, train


def test_choices_cover_guarded_and_displaced_mines_in_either_hq():
    rng = Random(7)
    for split, valid in (("train", range(8)), ("test", [9]), ("dev", [8])):
        for _ in range(3):
            choices = pool(rng, split)
            assert len(choices) == 9
            for i, h in enumerate(choices):
                assert bucket(h) in valid
                Game([-x for x in h[::-1]] + h, 0)
                flag = h.index(12)
                if i < 8:
                    assert flag == 26 + 2 * (i % 2)
                guards = sum(h[j] == 11 for j in (flag - 1, flag + 1, flag - 5))
                if i < 6:
                    assert guards == (2 if i in (2, 3) else 3)
    with pytest.raises(ValueError):
        half(rng, "train", "mine", 0)


def test_frozen_opponents_balance_seats_and_starts():
    for step in (1, 2):
        games = Counter()
        for i in range(32):
            names = lineup(step, i)
            if names[0] != names[1]:
                side = names.index("current")
                games[names[1 - side], side, i // 2 % 2] += 1
        assert games == Counter(
            {
                (name, side, first): 1
                for name in ("old", "snapshot", "base")
                for side in (0, 1)
                for first in (0, 1)
            }
        )


def test_proof_is_independent_of_true_enemy_formation():
    torch.set_num_threads(1)
    choices = pool(Random(99), "test")
    actor = Joint()
    actor.search = Proof()
    decisions = []
    for other in choices:
        b = [-x for x in other[::-1]] + choices[0]
        v = Memory(private_setup(b, 0), 0, 0).decision()
        decisions.append(probabilities(actor, v))
    assert all(scores == decisions[0] for scores in decisions)


def test_new_policy_scored_as_black_in_swap():
    scores = {k: [1.0] * 64 for k in ("direct", "same_opening", "proof", "familiar", "swap")}
    assert report(scores, 9)["policy"]["score"] == 0.5
    scores["swap"] = [0.0] * 64
    assert report(scores, 9)["policy"]["score"] == 1.0


def test_resume_matches_uninterrupted_training(tmp_path):
    initial = tmp_path / "initial.pt"
    torch.manual_seed(3)
    torch.save(dict(actor=Joint().state_dict(), opening=Opening().state_dict()), initial)
    whole, first, next_part = (tmp_path / n for n in ("whole", "first", "next"))
    train(initial, whole, 100, 2)
    train(initial, first, 100, 1)
    train(initial, next_part, 100, 2, first / "1.pt")
    for file in ("games.jsonl", "progress.jsonl"):
        assert list(records(whole / file)) == list(records(first / file)) + list(
            records(next_part / file)
        )
    a, b = [torch.load(d / "2.pt", weights_only=True) for d in (whole, next_part)]
    for name in ("actor", "opening", "critic", "snapshot", "snapshot_open"):
        assert all(torch.equal(t, b[name][k]) for k, t in a[name].items())
    with pytest.raises(ValueError, match="incompatible"):
        train(initial, tmp_path / "wrong", 101, 2, first / "1.pt")
