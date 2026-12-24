from random import Random

import pytest
import torch

from junqi.envs.game import Memory, bucket, private_setup
from junqi.models.policy import load_actor
from junqi.training.games import play
from scripts.layout_league import evaluate, hits, pair, predict, sample_half
from scripts.layout_memory import Remember


def test_same_board_both_starts_and_replay():
    rng = Random(4)
    tables = pair(rng, "screen", "flank", 0)
    assert tables[0].initial == tables[1].initial
    assert tables[0].initial is not tables[1].initial
    assert bucket(tables[0].initial[30:]) == 9
    assert bucket([-x for x in tables[0].initial[:30][::-1]]) == 9
    torch.set_num_threads(1)
    play(tables, {"fixed": load_actor("junqi/web/informed.pt")}, rng)
    stats = evaluate(tables, 123)
    assert stats["score"] == (stats["first"] + stats["second"]) / 2
    tables[0].first = 1
    with pytest.raises(ValueError, match="unpaired"):
        evaluate(tables, 123)


def test_predictions_ignore_camps_and_keep_history_separate():
    rng = Random(70)
    past = [sample_half(rng, "train", ("screen",)) for _ in range(10)]
    assert all(bucket(h) < 8 for h in past)
    assert predict(past)[1:4:2] == [1, 1]
    assert hits(past[0], past[0]) == 25
    assert predict([[2], [1]]) == [2]


def test_memory_uses_only_masked_view_and_never_restores_zero_weight():
    rng = Random(9)
    actor = load_actor("junqi/web/informed.pt")
    memory = Remember([sample_half(rng, "train", ("screen",)) for _ in range(10)])
    a, b = (pair(rng, "screen", layout, 0)[0] for layout in ("random", "center"))
    b.initial[30:] = a.initial[30:]
    views = [Memory(private_setup(t.initial, 0), 0, 0).decision() for t in (a, b)]
    assert a.initial != b.initial and views[0] == views[1]
    prior = [0.0] + [1.0] * (len(views[0].actions) - 1)
    x, y = [memory.refine(actor, v, prior) for v in views]
    assert x == y and x[0] == 0 and sum(x) == pytest.approx(1)
    assert any(abs(p - 1 / sum(prior)) > 1e-5 for p in x[1:])
