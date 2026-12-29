"""Remove hidden armies and both future lines before collecting teacher replies."""

import argparse
import json
from pathlib import Path

from junqi.envs.game import bucket, replay
from junqi.search.sampling import opening
from junqi.training.branches import decision
from scripts.contrast_data import join
from scripts.sampling_replay import observe


def cases(tag, folders, selected, valid):
    for row, source, _ in join(folders, selected, valid):
        replay(row)
        b = row["initial"]
        if not all(
            bucket(half) in ([8] if valid else range(8))
            for half in (b[30:], [-x for x in b[:30][::-1]])
        ):
            raise ValueError("invalid source split")
        t = source["t"]
        if row["events"][t][0] != source["p"]:
            raise ValueError("mismatched player")
        v = decision(row, t)
        public = {
            "first": v.history[0][0] if v.history else 0,
            "own": opening(v)[30:],
            "events": [[*h[:4], *h[5:]] for h in v.history],
        }
        if observe(public) != v:
            raise ValueError("could not reconstruct the masked view")
        yield {"key": [tag, source["idx"], t], "view": public, "moves": source["ms"]}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("selected", type=Path)
    p.add_argument("folders", nargs="+", type=Path)
    p.add_argument("--valid", action="store_true")
    for sample in cases(**vars(p.parse_args())):
        print(json.dumps(sample))
