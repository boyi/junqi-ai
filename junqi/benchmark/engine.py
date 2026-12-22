import argparse
import json
import time
from junqi._engine import benchmark


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    start = time.monotonic()
    red, black, draw, plies, flag, blocked = benchmark(args.games, args.seed)
    elapsed = time.monotonic() - start
    print(
        json.dumps(
            dict(
                games=args.games,
                seed=args.seed,
                red=red,
                black=black,
                draw=draw,
                plies=plies,
                flag=flag,
                blocked=blocked,
                seconds=round(elapsed, 3),
                games_per_sec=int(args.games / elapsed),
                replayed=red + black + draw,
            )
        )
    )


if __name__ == "__main__":
    main()
