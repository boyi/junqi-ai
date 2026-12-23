"""Cover correlated enemy identities and late blockade continuations."""

import json
from pathlib import Path

import pytest
import torch

from junqi._engine import attack_support
from junqi.search.balanced import sample
from junqi.search.evidence import Evidence
from junqi.search.short_plan import plan
from junqi.web.service import BUNDLED
from scripts.check_draws import choose
from scripts.confirm_candidate import prefix
from scripts.verify_containment import attack_decision, load_pair


def test_complete_worlds_keep_private_hq_decisions_shared():
    a = [0] * 60
    a[58], a[7], a[17], a[1], a[3] = 12, 6, -4, -12, -11
    b = a.copy()
    b[1], b[3] = b[3], b[1]
    for world in (a, b):
        assert plan([world], 0, 2, (7, 2)) == (7, 2)
        assert plan([world], 68, 2, (7, 2)) is None
    for panels in ([a, b], [b, a]):
        assert plan(panels, 0, 2, (7, 2)) is None
    b[17] = 0
    with pytest.raises(ValueError, match="different visible"):
        plan([a, b], 0, 2, (7, 2))
    with pytest.raises(ValueError, match="illegal"):
        plan([a], 0, 2, (7, 1))


def test_distinct_mobile_targets_do_not_yield_a_shared_one_move_win():
    # A lone enemy can be at 6 or 8. Both rank sets also admit a mine,
    # but the actual samples each have just one mobile defender.
    a = [0] * 60
    a[58], a[1], a[5], a[9], a[6], a[8] = 12, -12, 5, 4, -2, -11
    b = a.copy()
    b[6], b[8] = b[8], b[6]
    assert plan([a], 69, 1) == (5, 6)
    assert plan([b], 69, 1) == (9, 8)
    assert plan([a, b], 69, 1) is None


@pytest.mark.skipif("TACTIC-020" not in BUNDLED, reason="optional 020 weights")
def test_complete_formations_recover_a_blockade_overlooked_by_merged_ranks(tmp_path):
    torch.set_num_threads(1)
    data = torch.load(BUNDLED["TACTIC-020"], map_location="cpu", weights_only=True)
    data.update(relay=True, balanced=True, pooled=True, forcing=True, conditional=True)
    old, new = tmp_path / "024", tmp_path / "follow"
    torch.save(data, old)
    torch.save(dict(data, blockade=True), new)
    updated, base = load_pair(new, old, "blockade")
    cases = json.loads(Path(__file__).with_name("blockade_cases.json").read_text())
    for name, case in cases.items():
        v = prefix(case)
        assert v == prefix(case, 1)
        original, move = map(tuple, case["moves"])
        assert choose(base, v) == original and choose(updated, v) == move
        info = attack_decision(updated, v, original)
        assert info["remote"] and info["accept"]
        assert info["exact"] == (name == "correlation")
        assert info["moves"] == [original, move]
        assert info["counts"] == case["counts"] and info["check"] == case["check"]
        if info["exact"]:
            e = Evidence(v.history)
            rows = updated.search.distribution(e, v.history).tolist()
            worlds = [b for tag, n in (("attack", 16), ("attack-check", 32))
                      for b in sample(v, e, rows, tag=tag, count=n)]
            assert attack_support(v.board, v.quiet, worlds, [move]) == [(48, False)]
            assert plan(worlds, v.quiet, 1, move) is None
            assert plan(worlds[::-1], v.quiet, 2, move) == move
