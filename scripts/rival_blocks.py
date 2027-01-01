"""Paired differences by full four-game formation group, including both initiatives."""

import argparse
import json
from pathlib import Path

import numpy as np

from junqi.models import rival
from scripts.rival_report import Table, earlier, evaluate
from scripts.rival_rows import SPLITS
from scripts.screen_eval import report


def blocks(keys):
    if len(keys) % 4:
        raise ValueError("missing games")
    seen = set()
    for i in range(0, len(keys), 4):
        g, n = keys[i]
        if (
            n % 4 != 1
            or (g, n) in seen
            or keys[i : i + 4] != [(g, n + k) for k in range(4)]
        ):
            raise ValueError("incomplete formation block")
        seen.add((g, n))


def run(folder, record):
    totals = {k: [] for k in ("earlier", *rival.MODES)}
    lengths = []
    rows = []
    keys = []
    for path, parts in record:
        source = [json.loads(line) for line in Path(path).read_text().splitlines()]
        offset = 0
        for part in parts.split(","):
            data = Table(folder, part)
            blocks(data.games)
            for g, i in data.games:
                r = source[offset]
                if (part, g, i) != (
                    r["split"],
                    r["group"],
                    r["game"],
                ) or g not in SPLITS[part]:
                    raise ValueError("misaligned comparisons")
                offset += 1
            keys.extend(data.games)
            lengths.extend(data.lengths)
            for mode, values in totals.items():
                model = earlier() if mode == "earlier" else rival.load(folder, mode)
                values.append(evaluate(data, model)[:, :6].numpy())
        if offset != len(source):
            raise ValueError("unexpected rows")
        rows.extend(source)
    blocks(keys)
    report(rows, 4)
    sizes = np.asarray(lengths).reshape(-1, 4).sum(1)
    start = np.cumsum(sizes) - sizes
    arrays = {
        k: np.add.reduceat(np.concatenate(v), start, axis=0) for k, v in totals.items()
    }
    print("positions", sizes.sum())
    for k, v in arrays.items():
        print(k, (v.sum(0) / sizes.sum()).round(6))
    rng = np.random.default_rng(147)
    index = rng.integers(0, len(sizes), size=(5000, len(sizes)))
    for k in ("earlier", "basic", "local"):
        diff = arrays["context"] - arrays[k]
        samples = diff[index].sum(1) / sizes[index].sum(1)[:, None]
        print("context minus", k, np.quantile(samples, [0.025, 0.975], axis=0).round(6))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--record", action="append", nargs=2, required=True)
    run(**vars(p.parse_args()))
