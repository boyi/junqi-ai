"""Exercise the web adapter with private openings and synthetic public history."""

import json
from hashlib import sha256
from pathlib import Path
from shutil import copyfile

import pytest
from junqi._engine import Game

from junqi import challenge114 as challenge
from junqi import human
from junqi.envs.game import Memory, private_setup, rotate
from junqi.web.service import PlannedTrial, Service
from scripts.breakthrough_audit import cases
from scripts.window_audit import worlds

TAG = challenge.TAG
FIXTURE = Path(__file__).with_name("breakthrough_views.json")


def test_wrong_weights_fail_before_loading(tmp_path, monkeypatch):
    for name in (*challenge.FILES, "configs/challenge114.json"):
        source = challenge.ROOT / name
        dest = tmp_path / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if source.is_file():
            copyfile(source, dest)
        else:
            dest.write_bytes(b"missing")
    (tmp_path / challenge.FILES[-1]).write_text("[]")
    monkeypatch.setattr(
        challenge, "BreakthroughPlayer", lambda *a, **k: pytest.fail("loaded")
    )
    with pytest.raises(ValueError, match="weights"):
        challenge.load(tmp_path)


def test_private_catalog_guest_and_per_game_consent(tmp_path, monkeypatch):
    monkeypatch.setenv("JUNQI_STUDY", str(tmp_path))
    digest = sha256(b"loaded").hexdigest()
    service = Service(trials={TAG: (tmp_path / "unused", PlannedTrial(None, digest))})
    catalog = service.handle({"op": "catalog"})
    assert catalog["models"] == [TAG] and not catalog["logs"]
    with pytest.raises(ValueError):
        service.handle({"op": "new", "model": "TACTIC-061", "side": 0, "first": 0})
    consent = {"volunteer": True, "participant": "a" * 32}
    for extra in ({}, {**consent, "volunteer": 1}, {"volunteer": True}, consent):
        new = service.handle(dict(op="new", side=1, first=1, model=TAG, **consent))
        assert not list(tmp_path.iterdir())
        token = new["token"]
        state = service.handle(dict(op="begin", token=token, reveal=True, **extra))
        assert "opening" not in state and state["cells"].count(-13) == 25
        assert service.handle(dict(op="show", token=token, **consent)) == state
        if extra is not consent:
            assert not list(tmp_path.iterdir())
    (path,) = tmp_path.iterdir()
    assert path.stat().st_mode & 0o777 == 0o600
    record = json.loads(path.read_text())
    assert record["weights"] == digest and record["model"] == TAG
    assert "initial" not in record and "events" not in record and "token" not in record
    assert human.summarize(tmp_path, TAG, digest, record["code"])["unfinished"] == 1
    assert human.summarize(tmp_path, TAG, "other", record["code"])["started"] == 0


def replay_match(service, army, events, ai):
    first = events[0][0] ^ ai
    initial = [-r for r in reversed(army)] if ai else army
    token = service.handle({"op": "new", "model": TAG, "side": 1 - ai, "first": first})[
        "token"
    ]
    match = service.matches[token]
    match.setup = False
    match.initial = initial
    match.game = Game(initial, first)
    match.memories = [Memory(private_setup(initial, p), p, first) for p in (0, 1)]
    assert match.pending is None
    for event in events:
        match.move(rotate(event[1:3], ai))
    return token


@pytest.mark.skipif(
    not (challenge.ROOT / challenge.FILES[0]).is_file(), reason="needs local 061"
)
def test_real_service_interleaves_rotated_wins_in_compatible_worlds(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("JUNQI_STUDY", str(tmp_path))
    path, trial = challenge.load()
    service = Service(trials={TAG: (path, trial)})
    service.catalog()
    expected = [(46, 50), (46, 45), (50, 54), (41, 40), (57, 52)]
    games = {}
    for (v, _), record, move in zip(
        cases(FIXTURE), json.loads(FIXTURE.read_text()), expected, strict=True
    ):
        armies = [b for _, b in worlds(v, 113)]
        assert len(armies) == 2 and armies[0] != armies[1]
        for army in armies:
            for ai in (0, 1):
                token = replay_match(service, army, record["events"], ai)
                match = service.matches[token]
                assert match.memories[ai].decision() == v
                state = service.handle({"op": "show", "token": token, "reveal": True})
                assert tuple(state["events"][-1][1:3]) == rotate(move, ai)
                assert "opening" not in state and min(state["cells"]) == -13
                assert all(r >= 0 or r in (-12, -13) for r in state["cells"])
                assert match.pending.previous == v
                games[token] = ai, state
    assert len(games) == 20
    for _ in range(4):
        for token, (ai, state) in list(games.items()):
            before = len(state["events"])
            assert service.handle({"op": "show", "token": token}) == state
            state = service.handle(
                {"op": "move", "token": token, "action": state["legal"][0]}
            )
            assert len(state["events"]) == before + 2
            if state["result"]:
                assert state["result"][0] == ai
                assert -13 in state["opening"]
                revealed = service.handle(
                    {"op": "show", "token": token, "reveal": True}
                )
                assert -13 not in revealed["opening"]
                del games[token]
            else:
                games[token] = ai, state
    assert not games and not list(tmp_path.iterdir())


@pytest.mark.skipif(
    not (challenge.ROOT / challenge.FILES[0]).is_file(), reason="needs local 061"
)
def test_private_evaluation_both_initiatives(tmp_path, monkeypatch):
    from random import Random

    monkeypatch.setenv("JUNQI_STUDY", str(tmp_path))
    monkeypatch.setattr("junqi.web.service.SystemRandom", lambda: Random(215))
    path, trial = challenge.load()
    service = Service(trials={TAG: (path, trial)})
    service.catalog()
    rng = Random(115)
    for side in (0, 1):
        new = service.handle({"op": "new", "model": TAG, "side": side, "first": 0})
        token = new["token"]
        state = service.handle(
            {"op": "begin", "token": token, "volunteer": True, "participant": "a" * 32}
        )
        while not state["result"]:
            assert "opening" not in state
            state = service.handle(
                {"op": "move", "token": token, "action": rng.choice(state["legal"])}
            )
        assert service.handle({"op": "show", "token": token}) == state
    stats = human.summarize(tmp_path, TAG, trial.digest, human.engine_version())
    assert stats["started"] == stats["completed"] == stats["audit"]["games"] == 2
    assert stats["both_initiatives"]["browsers"] == 1
    assert stats["ai_first"]["n"] == stats["ai_second"]["n"] == 1
    assert service.catalog()["logs"] == []


def test_link_only_changes_home_once():
    from deploy.duel_link import linked, linked114

    page = (challenge.ROOT / "junqi/web/index.html").read_text()
    old = linked(page, page)
    new = linked114(old, page)
    assert new.count('href="./duel-114.html"') == new.count('href="./duel.html"') == 1
    with pytest.raises(ValueError):
        linked114(new, page)
    with pytest.raises(ValueError):
        linked114(old, "<html></html>")


def test_proxy_only_routes_exact_opted_in_path(monkeypatch):
    from http.client import HTTPConnection
    from http.server import HTTPServer
    from threading import Thread

    from deploy import static_site

    calls = []

    class Backend:
        status = 200

        def __init__(self, host, port, timeout):
            assert host == "127.0.0.1"
            calls.append(port)

        def request(self, method, url, body, headers):
            assert (method, url, body) == ("POST", "/api", b"{}")
            assert headers == {"Content-Type": "application/json"}

        def getresponse(self):
            return self

        def read(self):
            return b"{}"

        def close(self):
            pass

    monkeypatch.setattr(static_site, "HTTPConnection", Backend)
    with HTTPServer(("127.0.0.1", 0), static_site.GameSite) as proxy:
        thread = Thread(target=proxy.serve_forever, daemon=True)
        thread.start()

        def post(path, **headers):
            client = HTTPConnection(*proxy.server_address, timeout=3)
            try:
                client.request(
                    "POST", path, b"{}", {"Content-Type": "application/json", **headers}
                )
                response = client.getresponse()
                response.read()
                return response.status
            finally:
                client.close()

        try:
            route = "/junqi/114/api"
            assert post(route) == 404
            monkeypatch.setattr(static_site.GameSite, "challenge114", True)
            assert (
                post(route + "/") == post(route + "?x") == post("/junqi/113/api") == 404
            )
            assert post(route, Origin="http://other") == 403
            assert post(route, **{"Content-Type": "text/plain"}) == 415
            assert post(route, Cookie="not-forwarded") == post("/junqi/api") == 200
            assert calls == [18822, 18821]
            path = "/junqi/119/api"
            assert post(path) == 404
            monkeypatch.setattr(static_site.GameSite, "challenge119", True)
            assert post(path + "/") == post(path + "?x") == 404
            assert post(path, Origin="http://other") == 403
            assert post(path, Cookie="not-forwarded") == post(route) == 200
            assert calls == [18822, 18821, 18823, 18822]
            latest = "/junqi/140/api"
            assert post(latest) == 404
            monkeypatch.setattr(static_site.GameSite, "challenge140", True)
            assert post(latest + "/") == post(latest + "?x") == 404
            assert post(latest, Origin="http://other") == 403
            assert post(latest, Cookie="not-forwarded") == post(path) == 200
            assert calls[-2:] == [18824, 18823]
        finally:
            proxy.shutdown()
            thread.join()
