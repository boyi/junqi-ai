import json

import pytest
import torch

from junqi.duel import duel
from junqi.envs.game import replay
from junqi.training.storage import records
from junqi.web.service import BUNDLED
from scripts.verify_containment import compare, load_pair, read_run


def test_pairing_and_logs(tmp_path):
    stats = duel("rule", "random", 4, 1234, tmp_path)
    assert stats["win"] + stats["draw"] + stats["loss"] == 4
    games = list(records(tmp_path / "replay.jsonl"))
    for i in (0, 2):
        a, b = games[i : i + 2]
        assert a["players"] == b["players"][::-1]
        assert a["initial"] == b["initial"]
        assert a["first"] == b["first"] == i // 2
        assert replay(a).is_terminal() and replay(b).is_terminal()


def test_containment_verifier_rejects_unpaired_or_repeated_rule_games(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    for folder in (a, b):
        duel(BUNDLED["TACTIC-001"], "rule", 2, 164, folder, split="test")
    result = compare(None, None, [[a, b]], True, 10)
    assert result["delta_ci95"] == [0, 0] and result["pairs"] == 1
    with pytest.raises(ValueError, match="repeated"):
        compare(None, None, [[a, b], [a, b]], True, 10)
    path = b / "replay.jsonl"
    rows = list(records(path))
    rows[1]["first"] = 1
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="initiative"):
        read_run(b, "rule")


def test_containment_only_ablation(tmp_path):
    base = BUNDLED["TACTIC-010"]
    raw = torch.load(base, weights_only=True)
    path = tmp_path / "candidate.pt"
    torch.save(raw | dict(contain=True), path)
    candidate, original = load_pair(path, base)
    assert candidate.search.contain and not original.search.contain
    with pytest.raises(ValueError, match="containment off"):
        load_pair(path, path)
    next(iter(raw["ranks"].values())).add_(1)
    torch.save(raw | dict(contain=True), path)
    with pytest.raises(AssertionError):
        load_pair(path, base)
