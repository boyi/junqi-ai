import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path

import torch

from junqi.web.service import Service


class Handler(BaseHTTPRequestHandler):
    service = Service()

    def reply(self, content, mime, status=200):
        self.send_response(status)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self):
        if self.path.partition("?")[0] != "/":
            return self.send_error(404)
        self.reply(Path(__file__).with_name("web").joinpath("index.html").read_bytes(), "text/html")

    def do_POST(self):
        hosts = {f"{h}:{self.server.server_port}" for h in ("127.0.0.1", "localhost")}
        host = self.headers.get("Host")
        if host not in hosts or self.headers.get("Origin", "http://" + host) != "http://" + host:
            return self.send_error(403)
        length = int(self.headers.get("Content-Length", "0"))
        if (
            self.path != "/api"
            or not 0 < length < 4096
            or self.headers.get_content_type() != "application/json"
        ):
            return self.send_error(400)
        try:
            data = self.service.handle(json.loads(self.rfile.read(length)))
            self.reply(json.dumps(data).encode(), "application/json")
        except (ValueError, TypeError, IndexError, KeyError, OverflowError) as e:
            self.reply(json.dumps({"error": str(e)}).encode(), "application/json", 400)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8821)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with HTTPServer(("127.0.0.1", args.port), Handler) as server:
        print(f"http://127.0.0.1:{server.server_port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
