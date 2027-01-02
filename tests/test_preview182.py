"""The 182 preview must not publish the source tree or route older games."""

from contextlib import contextmanager
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from threading import Thread
from unittest.mock import patch

from deploy import private182, static_site


@contextmanager
def running(site):
    with ThreadingHTTPServer(("127.0.0.1", 0), site) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()

        def request(method, path, **headers):
            conn = HTTPConnection(*server.server_address, timeout=4)
            try:
                body = b'{"op":"catalog"}' if method == "POST" else None
                conn.request(
                    method, path, body, {"Content-Type": "application/json", **headers}
                )
                response = conn.getresponse()
                return response.status, response.headers, response.read()
            finally:
                conn.close()

        try:
            yield request
        finally:
            server.shutdown()
            thread.join()


def test_allow_only_the_invitation(monkeypatch, tmp_path):
    page = tmp_path / "duel-182.html"
    page.write_bytes(b"<title>182</title>")
    (tmp_path / "private.json").write_bytes(b"not public")
    monkeypatch.setattr(private182, "HTML", page)
    with running(private182.Preview) as request:
        for path in ("/", "/junqi/"):
            status, headers, body = request("GET", path)
            assert status == 302 and headers["Location"] == private182.PAGE and not body
        status, headers, body = request("GET", private182.PAGE)
        assert status == 200 and body == page.read_bytes()
        assert headers["Cache-Control"] == "no-store"
        status, headers, body = request("HEAD", private182.PAGE)
        assert (
            status == 200
            and int(headers["Content-Length"]) == len(page.read_bytes())
            and not body
        )
        for path in (
            "/private.json",
            "/junqi/api",
            "/junqi/duel-140.html",
            "/deploy/",
            "/junqi/../private.json",
        ):
            assert request("GET", path)[0] == 404
            assert request("HEAD", path)[0] == 404
        assert request("GET", private182.PAGE, Host="example.invalid")[0] == 403


def test_182_is_the_only_post_in_preview_and_opt_in_on_shared_site(monkeypatch):
    calls = []

    def forward(port, body):
        calls.append((port, body))
        return 200, b"{}"

    monkeypatch.setattr(static_site, "forward", forward)
    path = "/junqi/182/api"
    with running(private182.Preview) as request:
        assert request("POST", path, Origin="http://example.invalid")[0] == 403
        assert request("POST", path, Host="example.invalid")[0] == 403
        for other in [
            "/junqi/api",
            "/junqi/180/api",
            path + "/",
            path + "?version=180",
        ]:
            assert request("POST", other)[0] == 404
        assert request("POST", path)[0] == 200

    class Shared(static_site.GameSite):
        challenge180 = True

    with running(Shared) as request:
        assert request("POST", path)[0] == 404
        Shared.challenge182 = True
        assert request("POST", path)[0] == 200
        assert request("POST", "/junqi/180/api")[0] == 200
        assert request("POST", "/junqi/api")[0] == 200
    assert calls == [(p, b'{"op":"catalog"}') for p in (18827, 18827, 18825, 18821)]


def test_preview_versions_do_not_share_routes(monkeypatch):
    assert private182.VERSIONS == {
        "182": (private182.Preview, 18828),
        "184": (private182.Preview184, 18830),
        "188": (private182.Preview188, 18832),
        "190": (private182.Preview190, 18834),
        "191": (private182.Preview191, 18836),
    }
    calls = []

    def forward(port, body):
        calls.append(port)
        return 200, b"{}"

    monkeypatch.setattr(static_site, "forward", forward)
    for current in private182.VERSIONS:
        handler = private182.VERSIONS[current][0]
        page, api = f"/junqi/duel-{current}.html", f"/junqi/{current}/api"
        with running(handler) as request:
            assert request("GET", "/")[1]["Location"] == page
            assert request("GET", page)[0] == request("HEAD", page)[0] == 200
            for other in private182.VERSIONS.keys() - {current}:
                assert request("GET", f"/junqi/duel-{other}.html")[0] == 404
                assert request("POST", f"/junqi/{other}/api")[0] == 404
            assert request("POST", "/junqi/api")[0] == 404
            assert request("POST", api, Origin="http://example.invalid")[0] == 403
            assert request("POST", api)[0] == 200
    with running(static_site.GameSite) as request:
        assert request("POST", "/junqi/184/api")[0] == 404
        assert request("POST", "/junqi/188/api")[0] == 404
        assert request("POST", "/junqi/190/api")[0] == 404
        assert request("POST", "/junqi/191/api")[0] == 404
    assert calls == [18827, 18829, 18831, 18833, 18835]


def test_preview_timeouts_allow_for_search():
    with patch.object(static_site, "HTTPConnection") as connect:
        for handler, _ in private182.VERSIONS.values():
            static_site.backend_request(handler.backend, b"{}")
            connect.assert_called_with("127.0.0.1", handler.backend, timeout=45)
        static_site.backend_request(18824, b"{}")
        connect.assert_called_with("127.0.0.1", 18824, timeout=15)


def test_shared_191_is_opt_in_and_preserves_older_games(monkeypatch):
    class Shared(static_site.GameSite):
        challenge114 = challenge119 = challenge140 = True

    calls = []

    def forward(port, body):
        calls.append(port)
        return 200, b"{}"

    monkeypatch.setattr(static_site, "forward", forward)
    path = "/junqi/191/api"
    with running(Shared) as request:
        assert request("POST", path)[0] == 404
        Shared.challenge191 = True
        for suffix in ("/", "?v=140"):
            assert request("POST", path + suffix)[0] == 404
        for version in ("180", "182", "184", "188", "190"):
            assert request("POST", f"/junqi/{version}/api")[0] == 404
        assert request("POST", path, Origin="http://example.invalid")[0] == 403
        assert request("POST", path, Host="example.invalid")[0] == 403
        for prefix in ("", "114/", "119/", "140/", "191/"):
            status, headers, _ = request("POST", f"/junqi/{prefix}api")
            assert status == 200 and headers["Cache-Control"] == "no-store"
        assert calls == [18821, 18822, 18823, 18824, 18835]
