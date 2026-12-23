import json
from random import Random

import pytest
import torch

from junqi.human import engine_version, fingerprint, summarize
from junqi.web.service import BUNDLED, OPTIONAL, Service


def test_replay_cannot_install_or_override_challenge(tmp_path):
    for name in OPTIONAL:
        folder = tmp_path / name
        folder.mkdir()
        (folder / "replay.jsonl").write_text('{"events": []}\n')
        (folder / "actor.pt").touch()
        service = Service(tmp_path)
        assert name in service.catalog()["logs"]
        assert service.files.get(name) == BUNDLED.get(name)


@pytest.mark.parametrize("model", [
    "TACTIC-006", "TACTIC-007", "TACTIC-008", "TACTIC-009", "TACTIC-010", "TACTIC-012",
    *(name for name in OPTIONAL if name in BUNDLED),
])
def test_voluntary_storage_private_idempotent_and_separate(tmp_path, monkeypatch, model):
    torch.set_num_threads(1)
    folder = tmp_path / "private"
    monkeypatch.setenv("JUNQI_STUDY", str(folder))
    monkeypatch.setattr("junqi.web.service.SystemRandom", lambda: Random(127))
    service = Service(tmp_path / "public")
    assert model in service.catalog()["models"]

    def begin(**extra):
        token = service.handle(dict(op="new", model=model, side=0, first=1))["token"]
        return service.handle(dict(op="begin", token=token, **extra))

    begin()
    begin(volunteer="true", participant="1" * 32)
    begin(volunteer=True, participant="../../bad")
    assert not folder.exists()
    s = begin(volunteer=True, participant="a" * 32)
    token = s["token"]
    (path,) = folder.glob("*.json")
    started = json.loads(path.read_text())
    assert token not in path.read_text() and token not in path.name
    assert "initial" not in started and "events" not in started
    assert path.stat().st_mode & 0o077 == 0
    assert "participant" not in s and "opening" not in s
    rng = Random(10)
    while not s["result"]:
        s = service.handle(dict(op="move", token=token, action=rng.choice(s["legal"])))
    saved = path.read_text()
    assert token not in saved
    assert json.loads(saved)["events"] == s["events"]
    service.handle(dict(op="show", token=token, reveal=True))
    assert path.read_text() == saved
    assert not service.catalog()["logs"]
    begin(volunteer=True, participant="a" * 32)
    weights = BUNDLED[model]
    digest = fingerprint(weights, weights.stat().st_mtime_ns)
    summary = summarize(folder, model, digest, engine_version())
    assert summary["started"] == 2 and summary["browsers"] == 1
    assert summary["completed"] == summary["unfinished"] == summary["ai_first"]["n"] == 1
    assert summary["audit"]["games"] == 1
    assert summary["lower95"] == 0
    assert summary["both_initiatives"] == dict(browsers=0, ai_first=None, ai_second=None, score=None)
    assert summarize(folder, model, digest, "other")["started"] == 0
    assert summarize(folder, model, "other", engine_version())["started"] == 0


def test_balanced_scores_use_completed_initiatives_and_equal_browser_weights(tmp_path, monkeypatch):
    # Aggregate-only fixtures. Game replay is covered by the full match test.
    monkeypatch.setattr("junqi.human.inspect_game", lambda *args, **kwargs: {})
    outcomes = [
        ("a", 0, 1), ("a", 0, 1), ("a", 1, 0),
        ("b", 0, 2), ("b", 1, 0), ("b", 1, 1),
        ("c", 1, 0), ("c", 0, None),
    ]
    for n, (browser, first, winner) in enumerate(outcomes):
        rec = dict(
            consent=1, participant=browser * 32, model="TACTIC-016", weights="hash", code="test",
            first=first, side=1, players=["a", "human"],
        )
        if winner is not None:
            rec["result"] = [winner, "quiet" if winner == 2 else "flag"]
        (tmp_path / f"{n}.json").write_text(json.dumps(rec))
    summary = summarize(tmp_path, "TACTIC-016", "hash", "test")
    assert summary["browsers"] == 3 and summary["unfinished"] == 1
    assert summary["conservative_browser_score"] == pytest.approx((1 / 3 + 0.5 + 0.5) / 3)
    assert summary["both_initiatives"] == dict(browsers=2, ai_first=0.25, ai_second=0.75, score=0.5)
    assert summarize(tmp_path, "TACTIC-014", "hash", "test")["browsers"] == 0


def test_no_storage_does_not_break_game(tmp_path, monkeypatch):
    def unavailable(*args):
        raise OSError()

    monkeypatch.setattr("junqi.human.write_record", unavailable)
    api = Service(tmp_path)
    api.catalog()
    token = api.handle(dict(op="new", side=0, first=0, model="TACTIC-006"))["token"]
    state = api.handle(dict(op="begin", token=token, volunteer=True, participant="b" * 32))
    assert state["legal"] and state["record_error"]
