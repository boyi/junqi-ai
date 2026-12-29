"""Loopback-only, opt-in evaluation of the frozen 061, 082Q and 083 actors."""

import argparse
import json
from http.server import HTTPServer
from pathlib import Path

import torch

from junqi import human
from junqi.dashboard import Handler
from junqi.models.policy import load_actor
from junqi.web.service import Service
from scripts.afterstate_pairs import load
from scripts.route_trial import players
from scripts.search_arena import identical
from scripts.timing_trial import checkpoint


def trials(root):
    base, q = players(root)
    path = root / "083.pt"
    if not identical(load(path), checkpoint(root)):
        raise ValueError("expected matching 083 weights")
    return {
        "TACTIC-061": (root / "061.pt", base),
        "TACTIC-082Q": (root / "082.pt", q),
        "TACTIC-083": (path, load_actor(path)),
    }


def totals(models):
    for tag, (file, _) in models.items():
        digest = human.fingerprint(file, file.stat().st_mtime_ns)
        yield human.summarize(human.directory(), tag, digest, human.engine_version())


def serve(models, port):
    class Challenge(Handler):
        service = Service(trials=models)

        def log_message(self, fmt, *args):
            # Do not retain requests or the local browser's address.
            pass

    with HTTPServer(("127.0.0.1", port), Challenge) as server:
        print(f"http://127.0.0.1:{server.server_port}/?challenge=082Q", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("experiments"))
    parser.add_argument("--port", type=int, default=8830)
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    current = trials(args.root.resolve())
    if args.summary:
        print(json.dumps(list(totals(current)), ensure_ascii=False))
    else:
        serve(current, args.port)
