"""New complete fast-policy games, initiative swaps and physical-seat checks."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from junqi.formation_pool import WEB
from scripts import formation_arena as arena
from scripts.formation_eval import boards, verify

FAMILIES = (*WEB, "advanced", "random")


def pairs(seed, count):
    if count <= 0 or count % 32:
        raise ValueError("expected whole blocks of 32")
    rng = arena.stream(seed, "gates")
    seen = set()
    for _ in range(count // 32):
        own = []
        away = []
        for i in range(32):
            for row, arm in [(own, FAMILIES[i % 4]), (away, FAMILIES[i // 4 % 4])]:
                row.extend(arena.sample(rng, [arm], "test", 1, seen))
        yield boards(own, away)


def generate(group):
    rows = arena.play_batch(group, "plain")
    for a, b in zip(rows, arena.play_batch(group, "plain", True), strict=True):
        verify(a, b)
        a["players"] = ["base", "base"]
    return [rows[i : i + 2] for i in range(0, len(rows), 2)]


def run(output, base, seed, count, workers):
    with (
        output.open("x") as out,
        ProcessPoolExecutor(
            workers, initializer=arena.setup, initargs=(base, {})
        ) as pool,
    ):
        for index, block in enumerate(pool.map(generate, pairs(seed, count))):
            for i, pair in enumerate(block):
                n = index * 32 + i
                key = ["raw061", seed, n, 0]
                print(
                    json.dumps({"key": key, "pair": pair}, separators=(",", ":")),
                    file=out,
                )
            if index % 32 == 31:
                out.flush()
                print(n + 1, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--base", type=Path, default=Path("junqi/web/tactic061.pt"))
    p.add_argument("--seed", type=int, default=4500122)
    p.add_argument("--count", type=int, default=12288)
    p.add_argument("--workers", type=int, default=4)
    run(**vars(p.parse_args()))
