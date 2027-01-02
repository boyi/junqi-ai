"""Single-page loopback preview. Never serve a directory or other opponents."""

import argparse
from http.server import ThreadingHTTPServer
from io import BytesIO
from pathlib import Path

from .static_site import GameSite

PAGE = "/junqi/duel-182.html"
HTML = Path(__file__).resolve().parents[1] / "junqi/web/index.html"


class Preview(GameSite):
    challenge182 = True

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
            self.send_header("Location", PAGE)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return None
        if self.path != PAGE:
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
        if self.path != "/junqi/182/api":
            return self.send_error(404)
        super().do_POST()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=18828)
    args = parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", args.port), Preview) as http:
        http.serve_forever()
