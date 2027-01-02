"""The 182 preview must not publish the source tree or route older games."""

from contextlib import contextmanager
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from threading import Thread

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
