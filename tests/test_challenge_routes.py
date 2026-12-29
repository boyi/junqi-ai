from pathlib import Path

import pytest

from junqi.web.service import Service
from scripts.challenge_routes import totals, trials


def test_reserved_model_cannot_come_from_replay_directory(tmp_path):
    folder = tmp_path / "TACTIC-082Q"
    folder.mkdir()
    (folder / "replay.jsonl").write_text('{"events":[]}\n')
    (folder / "actor.pt").touch()
    assert "TACTIC-082Q" not in Service(tmp_path).catalog()["models"]
    isolated = Service(tmp_path, trials={})
    assert isolated.catalog()["logs"] == []
    with pytest.raises(ValueError):
        isolated.handle({"op": "new", "model": "rule", "side": 1, "first": 1})


def test_local_catalog_and_optional_records_only_in_private_directory(
    tmp_path, monkeypatch
):
    root = Path(__file__).parents[1] / "experiments"
    if not (root / "083.pt").exists():
        pytest.skip("requires frozen trial")
    monkeypatch.setenv("JUNQI_STUDY", str(tmp_path))
    models = trials(root)
    svc = Service(trials=models)
    catalog = svc.handle({"op": "catalog"})
    assert catalog["models"] == ["TACTIC-061", "TACTIC-082Q", "TACTIC-083"]
    assert not catalog["logs"]
    for name in models:
        start = svc.handle({"op": "new", "model": name, "side": 1, "first": 0})
        state = svc.handle({"op": "begin", "token": start["token"]})
        assert len(state["events"]) == 1 and "opening" not in state
        assert all(r >= 0 or r in (-12, -13) for r in state["cells"])
    assert not list(tmp_path.iterdir())
    state = svc.handle({"op": "new", "model": "TACTIC-082Q", "side": 0, "first": 0})
    svc.handle(
        {
            "op": "begin",
            "token": state["token"],
            "volunteer": True,
            "participant": "0" * 32,
        }
    )
    data = list(totals(models))
    assert [x["started"] for x in data] == [0, 1, 0]
    assert not any(x["completed"] for x in data)
    assert not svc.catalog()["logs"]
