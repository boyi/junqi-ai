"""Guard the versioned invitation on the existing setup page."""

from http.client import HTTPConnection
from http.server import HTTPServer
from pathlib import Path
from threading import Thread

import pytest

from deploy import static_site
from deploy.duel_link import linked119, linked140, linked180, linked191

ROOT = Path(__file__).parents[1]


@pytest.mark.parametrize("version, transform", [("180", linked180), ("191", linked191)])
def test_offer_keeps_every_previous_challenge(version, transform):
    page = (ROOT / "junqi/web/index.html").read_text()
    first = '  </style><a href="./duel.html"></a><a href="./duel-114.html"></a><button id="begin"></button>      <div id="board"></div>'
    old = linked140(linked119(first, page), page)
    home = transform(old, page)
    for slug in ("duel", "duel-114", "duel-119", "duel-140", f"duel-{version}"):
        assert home.count(f'href="./{slug}.html"') == 1
    for source, duel in (
        (home, page),
        (first, page),
        (old, page.replace(f"./{version}/api", "./140/api")),
    ):
        with pytest.raises(ValueError):
            transform(source, duel)


def test_180_requires_explicit_proxy_flag_and_exact_path(monkeypatch):
    called = []

    def forward(port, body):
        called.append((port, body))
        return 200, b"{}"

    class Site(static_site.GameSite):
        challenge140 = True

    monkeypatch.setattr(static_site, "forward", forward)
    with HTTPServer(("127.0.0.1", 0), Site) as http:
        thread = Thread(target=http.serve_forever, daemon=True)
        thread.start()
        try:

            def post(path):
                conn = HTTPConnection(*http.server_address, timeout=3)
                try:
                    conn.request(
                        "POST", path, b"{}", {"Content-Type": "application/json"}
                    )
                    resp = conn.getresponse()
                    resp.read()
                    return resp.status
                finally:
                    conn.close()

            assert post("/junqi/180/api") == 404
            Site.challenge180 = True
            assert post("/junqi/180/api?version=140") == 404
            for url in ("/junqi/140/api", "/junqi/180/api", "/junqi/api"):
                assert post(url) == 200
            assert called == [(18824, b"{}"), (18825, b"{}"), (18821, b"{}")]
        finally:
            http.shutdown()
            thread.join()
