from junqi.duel import duel
from junqi.envs.game import replay
from junqi.training.storage import records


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
