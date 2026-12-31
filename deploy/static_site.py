"""Keep the existing Python file server and proxy only the Junqi POST route."""

import argparse
import json
from functools import partial
from http.client import HTTPConnection, HTTPException
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer


class GameSite(SimpleHTTPRequestHandler):
    # Keep the browser connection warm across moves. The single-threaded
    # inference server still gets a short-lived loopback connection per POST.
    challenge114 = False
    challenge119 = False
    challenge140 = False
    protocol_version = "HTTP/1.1"
    timeout = 60
    disable_nagle_algorithm = True

    def parse_request(self):
        if not super().parse_request():
            return False
        # File handlers never consume request bodies. Don't leave unread
        # bytes on a persistent connection for the next request.
        if self.command in ("GET", "HEAD") and (
            "Transfer-Encoding" in self.headers
            or self.headers.get_all("Content-Length", ["0"]) != ["0"]
        ):
            self.send_error(400)
            return False
        return True

    def do_POST(self):
        if self.path == "/junqi/api":
            backend_port = 18821
        elif self.challenge114 and self.path == "/junqi/114/api":
            backend_port = 18822
        elif self.challenge119 and self.path == "/junqi/119/api":
            backend_port = 18823
        elif self.challenge140 and self.path == "/junqi/140/api":
            backend_port = 18824
        else:
            return self.send_error(404)
        address, port = self.connection.getsockname()[:2]
        host = f"{address}:{port}"
        if (
            self.headers.get("Host") != host
            or self.headers.get("Origin", f"http://{host}") != f"http://{host}"
        ):
            return self.send_error(403)
        if self.headers.get_content_type() != "application/json":
            return self.send_error(415)
        if (
            self.headers.get("Transfer-Encoding")
            or len(self.headers.get_all("Content-Length", [])) != 1
        ):
            return self.send_error(400)
        try:
            length = int(self.headers["Content-Length"])
            if not 0 < length < 4096:
                return self.send_error(413)
            self.connection.settimeout(10)
            body = self.rfile.read(length)
            self.connection.settimeout(self.timeout)
            if len(body) != length or not isinstance(json.loads(body), dict):
                return self.send_error(400)
        except (ValueError, TimeoutError, RecursionError):
            return self.send_error(400)

        # Never forward a client-supplied URL, cookies, or credentials.
        backend = HTTPConnection("127.0.0.1", backend_port, timeout=15)
        try:
            backend.request("POST", "/api", body, {"Content-Type": "application/json"})
            response = backend.getresponse()
            payload = response.read()
        except (OSError, HTTPException):
            return self.send_error(502)
        finally:
            backend.close()
        self.send_response(response.status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("port", type=int)
    parser.add_argument("--bind", required=True)
    parser.add_argument("--directory", required=True)
    parser.add_argument("--challenge-114", action="store_true")
    parser.add_argument("--challenge-119", action="store_true")
    parser.add_argument("--challenge-140", action="store_true")
    args = parser.parse_args()
    GameSite.challenge114 = args.challenge_114
    GameSite.challenge119 = args.challenge_119
    GameSite.challenge140 = args.challenge_140
    handler = partial(GameSite, directory=args.directory)
    with ThreadingHTTPServer((args.bind, args.port), handler) as site:
        site.serve_forever()
