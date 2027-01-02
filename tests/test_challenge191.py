"""Only the certified guard, with a separate opt-in version and log."""

from pathlib import Path

import pytest
import torch

from junqi import challenge190, challenge191
from junqi.models.flag_signal import public
from junqi.search import relay_guard
from junqi.search.sampling import opening
from junqi.web.service import Service
from scripts.relay_audit import fixture


@pytest.fixture(scope="module")
def trial():
    root = Path(__file__).resolve().parents[1]
    if not all((root / name).is_file() for name in challenge191.FILES):
        pytest.skip("requires frozen weights")
    torch.set_num_threads(1)
    return challenge191.load()


@pytest.mark.parametrize("counter, expected", [(True, (59, 54)), (False, (21, 17))])
def test_challenge_matches_prior(trial, counter, expected):
    player = trial[1].player
    assert not player.simulate
    v, old = fixture(counter)
    args = opening(v), 0, v.history[0][0], public(v)
    assert player.base.step(*args)[0] == old
    move, state = player.step(*args)
    assert move == expected and isinstance(state, relay_guard.Cover)


def test_private_study(trial, tmp_path, monkeypatch):
    monkeypatch.setenv("JUNQI_STUDY", str(tmp_path))
    service = Service(trials={challenge191.TAG: trial})
    assert service.catalog()["models"] == [challenge191.TAG]
    new = {"op": "new", "model": challenge191.TAG, "side": 0, "first": 0}
    with pytest.raises(ValueError):
        service.handle({**new, "model": challenge190.TAG})
    guest = service.handle(new)["token"]
    service.handle({"op": "begin", "token": guest})
    assert not list(tmp_path.iterdir())
    registered = service.handle(new)["token"]
    service.handle(
        {"op": "begin", "token": registered, "volunteer": True, "participant": "e" * 32}
    )
    stats = challenge191.report(trial[1])
    assert stats["model"] == challenge191.TAG
    assert stats["started"] == stats["unfinished"] == 1 and stats["completed"] == 0
