"""Loopback-only, opt-in evaluation of the 061, 082Q, 083 and optional 084 to 087 actors."""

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


def trials(
    root,
    *,
    include_084=False,
    include_085=False,
    include_086=False,
    include_087=False,
    include_088=False,
):
    base, q = players(root)
    path = root / "083.pt"
    if not identical(load(path), checkpoint(root)):
        raise ValueError("expected matching 083 weights")
    models = {
        "TACTIC-061": (root / "061.pt", base),
        "TACTIC-082Q": (root / "082.pt", q),
        "TACTIC-083": (path, load_actor(path)),
    }
    if include_084 or include_085 or include_086 or include_087 or include_088:
        from scripts.clearance_trial import checkpoint as clearance_checkpoint

        path = root / "084.pt"
        if not identical(load(path), clearance_checkpoint(root)):
            raise ValueError("expected matching 084 weights")
        models["TACTIC-084"] = path, load_actor(path)
    if include_085 or include_086 or include_087 or include_088:
        from scripts.intent_trial import checkpoint as intent_checkpoint

        path = root / "085.pt"
        if not identical(load(path), intent_checkpoint(root)):
            raise ValueError("expected matching 085 weights")
        models["TACTIC-085"] = path, load_actor(path)
    if include_086 or include_087 or include_088:
        from scripts.matched_trial import checkpoint as matched_checkpoint

        path = root / "086.pt"
        if not identical(load(path), matched_checkpoint(root)):
            raise ValueError("expected matching 086 weights")
        models["TACTIC-086"] = path, load_actor(path)
    if include_087 or include_088:
        from scripts.camp_trial import checkpoint as camp_checkpoint

        path = root / "087.pt"
        if not identical(load(path), camp_checkpoint(root)):
            raise ValueError("expected matching 087 weights")
        models["TACTIC-087"] = path, load_actor(path)
    if include_088:
        from scripts.paired_trial import checkpoint as paired_checkpoint

        path = root / "088.pt"
        if not identical(load(path), paired_checkpoint(root)):
            raise ValueError("expected matching 088 weights")
        models["TACTIC-088"] = path, load_actor(path)
    return models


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
        code = "084" if "TACTIC-084" in models else "082Q"
        if "TACTIC-085" in models:
            code = "085"
        if "TACTIC-086" in models:
            code = "086"
        if "TACTIC-087" in models:
            code = "087"
        if "TACTIC-088" in models:
            code = "088"
        print(f"http://127.0.0.1:{server.server_port}/?challenge={code}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("experiments"))
    parser.add_argument("--port", type=int, default=8830)
    parser.add_argument("--summary", action="store_true")
    parser.add_argument("--include-084", action="store_true")
    parser.add_argument("--include-085", action="store_true")
    parser.add_argument("--include-086", action="store_true")
    parser.add_argument("--include-087", action="store_true")
    parser.add_argument("--include-088", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    current = trials(
        args.root.resolve(),
        include_084=args.include_084,
        include_085=args.include_085,
        include_086=args.include_086,
        include_087=args.include_087,
        include_088=args.include_088,
    )
    if args.summary:
        print(json.dumps(list(totals(current)), ensure_ascii=False))
    else:
        serve(current, args.port)
