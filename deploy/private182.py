"""Single-page loopback preview. Never serve a directory or other opponents."""

import argparse
from http.server import ThreadingHTTPServer
from io import BytesIO
from pathlib import Path

from .static_site import GameSite

PAGE = "/junqi/duel-182.html"
HTML = Path(__file__).resolve().parents[1] / "junqi/web/index.html"


class Preview(GameSite):
    page = PAGE
    api = "/junqi/182/api"
    backend = 18827

    def log_message(self, *args):
        pass

    def parse_request(self):
        if not super().parse_request():
            return False
        expected = f"127.0.0.1:{self.server.server_port}"
        if self.headers.get_all("Host") != [expected]:
            self.send_error(403)
            return False
        return True

    def send_head(self):
        # Both GET and HEAD use this method. Never call the file handler.
        if self.path in ("/", "/junqi/"):
            self.send_response(302)
            self.send_header("Location", self.page)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return None
        if self.path != self.page:
            return self.send_error(404)
        body = HTML.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Security-Policy", "frame-ancestors 'none'")
        self.send_header("Referrer-Policy", "no-referrer")
        self.end_headers()
        return BytesIO(body)

    def do_POST(self):
        if self.path != self.api:
            return self.send_error(404)
        self.proxy_to(self.backend)


class Preview184(Preview):
    page = "/junqi/duel-184.html"
    api = "/junqi/184/api"
    backend = 18829


class Preview188(Preview):
    page = "/junqi/duel-188.html"
    api = "/junqi/188/api"
    backend = 18831


class Preview190(Preview):
    page = "/junqi/duel-190.html"
    api = "/junqi/190/api"
    backend = 18833


class Preview191(Preview):
    page = "/junqi/duel-191.html"
    api = "/junqi/191/api"
    backend = 18835


VERSIONS = {
    "182": (Preview, 18828),
    "184": (Preview184, 18830),
    "188": (Preview188, 18832),
    "190": (Preview190, 18834),
    "191": (Preview191, 18836),
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", choices=VERSIONS, default="182")
    parser.add_argument("--port", type=int)
    args = parser.parse_args()
    site, default_port = VERSIONS[args.version]
    port = default_port if args.port is None else args.port
    with ThreadingHTTPServer(("127.0.0.1", port), site) as http:
        http.serve_forever()
