"""Measure how predictable each opening is from unrelated past games."""

import argparse
import json
from random import Random
from statistics import mean

from scripts.layout_league import hits, predict, sample_half


def sample(names, seed, n=100, trials=50):
    rng = Random(seed)
    fronts, bombs, correct, predicted_front, predicted_bombs = [], [], [], [], []
    for _ in range(trials):
        history = [sample_half(rng, "train", names) for _ in range(n)]
        guess = predict(history)
        for _ in range(n):
            half = sample_half(rng, "test", names)
            fronts.append(half[:5].count(1))
            bombs.append(half[5:10].count(10))
            correct.append(hits(guess, half))
            predicted_front.append(hits(guess[:5], half[:5]))
            predicted_bombs.append(sum(a == b == 10 for a, b in zip(guess, half, strict=True)))
    return dict(
        front_engineers=mean(fronts),
        second_bombs=mean(bombs),
        guessed=mean(correct),
        guessed_front=mean(predicted_front),
        guessed_bombs=mean(predicted_bombs),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=444000)
    args = parser.parse_args()
    print(
        json.dumps(
            {
                "+".join(names): sample(names, args.seed + i)
                for i, names in enumerate([("screen",), ("reserve",), ("screen", "reserve")])
            },
            indent=2,
        )
    )
