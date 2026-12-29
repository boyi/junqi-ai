"""Independent follow-up for the universal last-exit rule."""

import argparse
from pathlib import Path

from scripts.last_exit_pairs import group, setup
from scripts.search_arena import schedule


def run(control, forced, out, seed, blocks, workers):
    duels = {"forced": ("forced", "control")}
    args = control, duels, {"forced": forced}
    schedule(out, seed, blocks, workers, duels, setup, args, group)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("control", "forced", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--seed", type=int, default=851601)
    p.add_argument("--blocks", type=int, default=1)
    p.add_argument("--workers", type=int, default=4)
    run(**vars(p.parse_args()))
