import pytest
import torch
from junqi.envs.game import View
from junqi.search.evidence import Evidence, ORIGINS
from scripts.live_belief import exchange, enrich, cutoff, network
from scripts.live_eval import summary, ROLES


def test_exchange_outcomes_and_information():
    p = [0.0] * 12
    p[8] = p[10] = 0.5
    assert exchange(1, p)[12:] == [0.5, 0.5, 0.0, 0.0, 0.5]
    assert exchange(8, p)[12:] == [0.0, 1.0, 0.0, 0.0, 0.0]
    assert exchange(9, p)[12:] == [0.0, 0.5, 0.5, 0.0, 0.5]
    assert exchange(2, [0.0] * 11 + [1.0])[12:] == [0.0, 0.0, 0.0, 1.0, 0.0]


def test_visible_rank_features_and_quiet_move():
    board = [0] * 60
    board[30], board[31], board[25] = 8, 1, -13
    v = View(tuple(board), (False,) * 60, 0, ((30, 25), (31, 36)))
    e = Evidence(v.history)
    uniform = enrich(v, v.actions, e, None)
    assert sum(uniform[:12]) == pytest.approx(1.0)
    assert uniform[9:12] == [0.0, 0.0, 0.0]
    rank = torch.zeros(25, 12)
    rank[ORIGINS.index(25), 8] = 1
    x = enrich(v, v.actions, e, rank)
    assert x[12:17] == [0.0, 1.0, 0.0, 0.0, 0.0]
    assert x[17:] == [0.0] * 17
    assert network()(torch.tensor([0.0] * 41 + x)).shape == (1,)


@pytest.mark.parametrize("k", [0, 1, 2, 3])
def test_each_category_has_exact_target_count(k):
    pred = torch.tensor([-0.3, 0.07, 0.13])
    assert int((pred > cutoff(pred, k)).sum()) == k


def test_pooled_policy_scores():
    row = {(o, k): [float(k == "learned" and o == "a")] * 32 for o in "ab" for k in ROLES}
    r = summary([(row, [])] * 3, 44)
    assert r["ab"]["learned-uniform"]["interval"] == [0.5, 0.5]
    assert r["a"]["learned-baseline"]["score"] == 1


def test_paired_audit_rejects_different_starts(tmp_path):
    import json
    from scripts.live_audit import pairs

    for name, first in (("baseline", 0), ("learned", 1)):
        (tmp_path / f"0000-a-{name}.jsonl").write_text(
            json.dumps(dict(initial=[], first=first)) + "\n"
        )
    with pytest.raises(ValueError, match="unpaired"):
        list(pairs(tmp_path, "baseline", "learned"))


def test_policy_receives_same_view_for_different_enemy_layouts():
    from random import Random
    from junqi.envs.game import private_setup, reconstruct
    from scripts.scale_play import half
    from scripts.live_belief import inputs, EMPTY

    rng = Random(34)
    own = half(rng, "train", "free")

    def observed(style):
        board = [-r for r in half(rng, "train", style)[::-1]] + own
        v = reconstruct(private_setup(board, 0), 0, 0, [])
        return v, inputs(Evidence(v.history), EMPTY)

    assert observed("advanced") == observed("screen")
