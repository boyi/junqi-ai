"""Keep the existing Python file server and proxy only the Junqi POST route."""

import argparse
import json
from functools import partial
from http.client import HTTPConnection, HTTPException
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer


def backend_request(port, body):
    """One short-lived loopback request. Do not forward cookies or caller URLs."""
    # Some challenges may resimulate multiple branches.
    timeout = 45 if port in (18827, 18829, 18831, 18833, 18835) else 15
    backend = HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        backend.request("POST", "/api", body, {"Content-Type": "application/json"})
        response = backend.getresponse()
        return response.status, response.read()
    finally:
        backend.close()


def setup_swaps(cells, side, formation):
    # Restore older frozen engines via their normal, validated swap operation.
    # Place flags first, then mines, then bombs: displacing a less restricted
    # piece into the donor's square cannot violate a placement restriction.
    if type(side) is not int or side not in (0, 1) or len(cells) != 60:
        raise ValueError("bad side")
    if (
        not isinstance(formation, list)
        or len(formation) != 30
        or any(type(x) is not int for x in formation)
    ):
        raise ValueError("bad layout")
    positions = list(range(29, -1, -1) if side else range(30, 60))
    own = [cells[i] for i in positions]
    if sorted(formation) != sorted(own):
        raise ValueError("bad pieces")
    for i, r in enumerate(formation):
        if (
            (r == 0) != (own[i] == 0)
            or (r == 12 and i not in (26, 28))
            or (r == 11 and i < 20)
            or (r == 10 and i < 5)
        ):
            raise ValueError("bad placement")
    swaps = []
    for i in sorted(range(30), key=formation.__getitem__, reverse=True):
        r = formation[i]
        if own[i] != r:
            j = next(k for k, x in enumerate(own) if x == r and formation[k] != x)
            own[i], own[j] = own[j], own[i]
            swaps.append((positions[i], positions[j]))
    return swaps


def forward(port, body):
    status, payload = backend_request(port, body)
    req = json.loads(body)
    if status != 200 or req.get("op") != "new" or "formation" not in req:
        return status, payload
    # Never use a submitted token. A partially restored setup must not be
    # presented as ready for play, and this path cannot begin or enrol it.
    state = json.loads(payload)
    if not state.get("setup") or state.get("side") != req.get("side"):
        raise ValueError("not a new game")
    token = state["token"]
    args = state["side"], req["formation"]
    for action in setup_swaps(state["cells"], *args):
        update = json.dumps({"op": "swap", "token": token, "action": action}).encode()
        status, payload = backend_request(port, update)
        if status != 200:
            return status, payload
    final = json.loads(payload)
    if (
        final.get("token") != token
        or not final.get("setup")
        or final["side"] != args[0]
        or setup_swaps(final["cells"], *args)
    ):
        raise ValueError("different layout")
    return status, payload


class GameSite(SimpleHTTPRequestHandler):
    # Keep the browser connection warm across moves. The single-threaded
    # inference server still gets a short-lived loopback connection per POST.
    challenge114 = False
    challenge119 = False
    challenge140 = False
    challenge180 = False
    challenge182 = False
    challenge191 = False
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
        elif self.challenge180 and self.path == "/junqi/180/api":
            backend_port = 18825
        elif self.challenge182 and self.path == "/junqi/182/api":
            backend_port = 18827
        elif self.challenge191 and self.path == "/junqi/191/api":
            backend_port = 18835
        else:
            return self.send_error(404)
        self.proxy_to(backend_port)

    def proxy_to(self, backend_port):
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

        try:
            status, payload = forward(backend_port, body)
        except (OSError, HTTPException, KeyError, TypeError):
            return self.send_error(502)
        except ValueError:
            status, payload = (
                400,
                json.dumps({"error": "布阵无效，请重新布阵。"}).encode(),
            )
        self.send_response(status)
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
    parser.add_argument("--challenge-180", action="store_true")
    parser.add_argument("--challenge-182", action="store_true")
    parser.add_argument("--challenge-191", action="store_true")
    args = parser.parse_args()
    GameSite.challenge114 = args.challenge_114
    GameSite.challenge119 = args.challenge_119
    GameSite.challenge140 = args.challenge_140
    GameSite.challenge180 = args.challenge_180
    GameSite.challenge182 = args.challenge_182
    GameSite.challenge191 = args.challenge_191
    handler = partial(GameSite, directory=args.directory)
    with ThreadingHTTPServer((args.bind, args.port), handler) as site:
        site.serve_forever()
