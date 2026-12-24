"""Replay every training game. No model or optimizer sees these diagnostics."""

from collections import Counter, defaultdict
import argparse
import json
from pathlib import Path
from statistics import mean

from junqi.envs.game import bucket, replay
from junqi.training.storage import records
from scripts.strategy import archive_step
from scripts.evolve import ARMS, SIZE, load


def verify(games, row):
    stats = Counter()
    outcomes = Counter()
    seats = Counter()
    for n, game in enumerate(games):
        board = game["initial"]
        halves = (board[30:], [-x for x in board[:30][::-1]])
        if any(bucket(h) >= 8 for h in halves):
            raise ValueError("training partition violation")
        side = n % 2
        role = ("base", "peer", "past", "memory")[(n // 64) % 4]
        if (
            game["game"] != n + 1
            or game["players"][side] != "current"
            or game["players"][1 - side] != role
            or game["first"] != n // 2 % 2
        ):
            raise ValueError("unbalanced training schedule")
        replay(game)
        winner = game["result"][0]
        outcomes[role] += 0.5 if winner == 2 else int(winner == side)
        seats[role, side, game["first"]] += 1
        stats["games"] += 1
        stats["decisions"] += sum(e[0] == side for e in game["events"])
        h = halves[side]
        stats["double_engineer"] += int(h[1] == h[3] == 1)
        stats["double_bomb"] += int(h[5:10].count(10) == 2)
    if (
        stats["games"] != row["games"]
        or stats["decisions"] != row["decisions"]
        or dict(outcomes) != row["train"]
        or len(seats) != 16
        or len(set(seats.values())) != 1
    ):
        raise ValueError("score or count mismatch")
    return stats


def audit(root, stop):
    config = json.loads((root / "config.json").read_text())
    archive = {}
    strategy = config.get("strategy", False)
    cuts = None
    totals = defaultdict(Counter)
    for generation in range(1, stop + 1):
        data = json.loads((root / f"g{generation:02}.json").read_text())
        rows = data["rows"]
        if sorted((r["arm"], r["index"]) for r in rows) != sorted(
            (a, i) for a in ARMS for i in range(SIZE)
        ):
            raise ValueError("missing or duplicate run")
        summary = {}
        for row in rows:
            arm = row["arm"]
            path = root / row["path"]
            if (
                load(path)["stats"] != row
                or row["generation"] != generation
                or row["games"] != 64 * config["batches"]
            ):
                raise ValueError("invalid checkpoint")
            games = path.with_suffix(".jsonl")
            if generation == 1 and arm == "evo":
                twin = root / "rl" / games.name
                if games.read_bytes() != twin.read_bytes():
                    raise ValueError("first generation controls diverged")
            totals[arm].update(verify(records(games), row))
            if strategy:
                i = row["index"]
                parent = (
                    f"init{i}.pt" if generation == 1 else f"{arm}/g{generation - 1:02}-{i:02}.pt"
                )
                if row["parent"] != parent:
                    raise ValueError("broken primary lineage")
                if arm == "evo" and generation > 1:
                    league = {item["path"] for item in archive.values()}
                    if row["donor"] not in league or row["history"] not in league:
                        raise ValueError("outside strategy archive")
                elif row["donor"] is not None:
                    raise ValueError("unexpected transfer")
            elif arm == "evo":
                k = tuple(row["cell"])
                if k not in archive or row["score"] > archive[k]["score"]:
                    archive[k] = row
        if strategy:
            extra = archive_step(root, rows, archive, cuts, config["seed"], generation)
            cuts = extra["cuts"]
            if any(data[k] != v for k, v in extra.items()):
                raise ValueError("behavior mismatch")
        if list(archive.values()) != data["archive"]:
            raise ValueError("archive mismatch")
        for arm in ARMS:
            cohort = [r for r in rows if r["arm"] == arm]
            summary[arm] = dict(
                totals[arm],
                cells=len(
                    {tuple(data["cells"][r["path"]] if strategy else r["cell"]) for r in cohort}
                ),
                dev=mean(r["score"] for r in cohort),
            )
        print(
            json.dumps(dict(generation=generation, archive=len(archive), summary=summary)),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--stop", type=int, default=10)
    audit(**vars(parser.parse_args()))
