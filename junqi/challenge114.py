"""Dedicated, loopback-only 114 challenge and private evaluation report."""

import argparse
import json
import os
from hashlib import sha256
from http.server import HTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from junqi import human
from junqi.dashboard import Handler
from junqi.search.breakthrough import BreakthroughPlayer
from junqi.web.service import PlannedTrial, Service

ROOT = Path(__file__).resolve().parents[1]
TAG = "TACTIC-114"
FILES = (
    "junqi/web/tactic061.pt",
    "configs/finish113.json",
    "configs/breakthrough114.json",
)


def load(root=ROOT):
    manifest = root / "configs/challenge114.json"
    raw = manifest.read_bytes()
    blobs = {name: (root / name).read_bytes() for name in FILES}
    expected = {name: sha256(data).hexdigest() for name, data in blobs.items()}
    if json.loads(raw) != {"model": TAG, "retry": False, "sha256": expected}:
        raise ValueError("unexpected 114 challenge weights or options")
    # The loaders accept paths. Give them only the bytes we verified.
    with TemporaryDirectory() as folder:
        paths = []
        for name, data in blobs.items():
            path = Path(folder) / Path(name).name
            path.write_bytes(data)
            paths.append(path)
        player = BreakthroughPlayer(*paths, retry=False)
    human.engine_version()
    return manifest, PlannedTrial(player, sha256(raw).hexdigest())


class ChallengeHandler(Handler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        self.send_error(404)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=18822)
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    os.environ.setdefault(
        "JUNQI_STUDY", str(Path.home() / ".local/state/junqi-ai/volunteers114")
    )
    path, trial = load()
    if args.summary:
        stats = human.summarize(
            human.directory(), TAG, trial.digest, human.engine_version()
        )
        print(json.dumps(stats, indent=2))
        return
    ChallengeHandler.service = Service(trials={TAG: (path, trial)})
    ChallengeHandler.service.catalog()
    with HTTPServer(("127.0.0.1", args.port), ChallengeHandler) as server:
        server.serve_forever()


if __name__ == "__main__":
    main()
