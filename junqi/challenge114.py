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


def verified(root, tag, files, name):
    manifest = root / "configs" / name
    raw = manifest.read_bytes()
    blobs = {name: (root / name).read_bytes() for name in files}
    expected = {name: sha256(data).hexdigest() for name, data in blobs.items()}
    if json.loads(raw) != {"model": tag, "retry": False, "sha256": expected}:
        raise ValueError(f"unexpected {tag} challenge weights or options")
    return manifest, sha256(raw).hexdigest(), blobs


def load(root=ROOT):
    manifest, digest, blobs = verified(root, TAG, FILES, "challenge114.json")
    # The loaders accept paths. Give them only the bytes we verified.
    with TemporaryDirectory() as folder:
        paths = []
        for name, data in blobs.items():
            path = Path(folder) / Path(name).name
            path.write_bytes(data)
            paths.append(path)
        player = BreakthroughPlayer(*paths, retry=False)
    human.engine_version()
    return manifest, PlannedTrial(player, digest)


class ChallengeHandler(Handler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        self.send_error(404)


def serve(tag, loader, port, folder, *, report=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=port)
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    os.environ.setdefault(
        "JUNQI_STUDY", str(Path.home() / ".local/state/junqi-ai" / folder)
    )
    path, trial = loader()
    if args.summary:
        stats = (
            report(trial)
            if report
            else human.summarize(
                human.directory(), tag, trial.digest, human.engine_version()
            )
        )
        print(json.dumps(stats, indent=2))
        return
    ChallengeHandler.service = Service(trials={tag: (path, trial)})
    ChallengeHandler.service.catalog()
    with HTTPServer(("127.0.0.1", args.port), ChallengeHandler) as server:
        server.serve_forever()


def main():
    serve(TAG, load, 18822, "volunteers114")


if __name__ == "__main__":
    main()
