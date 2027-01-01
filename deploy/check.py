"""Exercise the page, public API, AI response, privacy and replay via HTTP."""

import argparse
from http.client import HTTPConnection
import json


def check(host, port, expect=None):
    client = HTTPConnection(host, port, timeout=18)

    def request(method, path, body=None, origin=None):
        previous = client.sock
        headers = {"Content-Type": "application/json", "Origin": origin or f"http://{host}:{port}"}
        client.request(method, path, json.dumps(body) if body is not None else None, headers)
        response = client.getresponse()
        data = response.read()
        if response.status == 200:
            assert response.version == 11 and not response.will_close
            assert client.sock and (previous is None or client.sock is previous)
        return response.status, data

    def api(op, **kwargs):
        status, data = request("POST", "/junqi/api", dict(op=op, **kwargs))
        assert status == 200, (status, data[:100])
        return json.loads(data)

    assert request("GET", "/junqi")[0] == 301
    status, page = request("GET", "/junqi/")
    assert status == 200 and "双人暗棋".encode() in page
    assert b'fetch("./api"' in page or (b'fetch(endpoint,' in page and b': "./api"' in page)
    assert request("POST", "/junqi/api", {"op": "catalog"}, "https://invalid.example")[0] == 403
    catalog = api("catalog")
    assert "TACTIC-001" in catalog["models"]
    defended = (
        "TACTIC-016", "TACTIC-014", "TACTIC-012", "TACTIC-010", "TACTIC-009",
        "TACTIC-008", "TACTIC-007", "TACTIC-006", "TACTIC-020", "TACTIC-035", "TACTIC-037", "TACTIC-039", "TACTIC-044", "TACTIC-045", "TACTIC-051", "TACTIC-061", "TACTIC-062",
    )
    informed = (*defended, "TACTIC-005", "TACTIC-004")
    model = next(m for m in (*informed, "TACTIC-003", "TACTIC-001") if m in catalog["models"])
    if expect in ("TACTIC-020", "TACTIC-035", "TACTIC-037", "TACTIC-039", "TACTIC-044", "TACTIC-045", "TACTIC-051", "TACTIC-061", "TACTIC-062"):
        # Check opt-in challengers without changing the home preference.
        assert expect in catalog["models"]
        model = expect
    if expect:
        assert model == expect, (model, expect)
        assert f'"{model}"'.encode() in page, "challenge missing from the served page"
    for side in (0, 1):
        state = api("new", side=side, first=side, model=model)
        assert state["cells"].count(-13) == 25
        token = state["token"]
        game = api("begin", token=token)
        game = api("move", token=token, action=game["legal"][0], reveal=True)
        assert len(game["events"]) == 2 and game["turn"] == side and game["legal"]
        assert "opening" not in game and not any(-11 <= x < 0 for x in game["cells"])
    rec = api("review", log="TACTIC-001-vs-rule", game=1, side=0, ply=0, model="TACTIC-001")
    assert sum(choice[3] for choice in rec["choices"]) == 1
    assert abs(sum(choice[1] for choice in rec["choices"]) - 1) < 1e-5
    if model in informed and "TACTIC-003-cases" in catalog["logs"]:
        for game, ply, side in [(1, 37, 0), (2, 31, 0), (3, 34, 0), (4, 34, 0), (5, 33, 1)]:
            rec = api("review", log="TACTIC-003-cases", game=game, side=side, ply=ply, model=model)
            assert next(c[2] for c in rec["choices"] if c[3]) == 0
            assert abs(sum(c[2] for c in rec["choices"]) - 1) < 1e-5
    if model in defended and "TACTIC-005-cases" in catalog["logs"]:
        for game, step, side in [(1, 42, 1), (2, 50, 0), (3, 44, 0), (4, 28, 0), (5, 43, 1)]:
            rec = api(
                "review", log="TACTIC-005-cases", game=game, side=side, ply=step - 1, model=model
            )
            chosen = next(c for c in rec["choices"] if c[3])
            assert chosen[1] > 0 and chosen[2] == 0
            if game == 2:
                assert rec["beliefs"]["6"] == [11]
    client.close()
    print(f"http://{host}:{port}/junqi/ OK: keep-alive, page, origin, both colors, {model}, replay")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("host")
    parser.add_argument("port", type=int)
    parser.add_argument("--expect", choices=("TACTIC-062", "TACTIC-061", "TACTIC-051", "TACTIC-045", "TACTIC-044", "TACTIC-039", "TACTIC-037", "TACTIC-035", "TACTIC-020", "TACTIC-016", "TACTIC-014", "TACTIC-012"))
    check(**vars(parser.parse_args()))
