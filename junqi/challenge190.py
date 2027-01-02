"""Isolated opt-in evaluation of proven attacks on a known flag."""

from junqi import challenge114, challenge119, challenge184
from junqi.search import flag_tempo, secured_attack
from junqi.web.service import PlannedTrial

TAG = "TACTIC-190"
EXTRA = ("configs/signal187.json", "configs/cover186.json")
FILES = (*challenge119.FILES, *EXTRA)


def load(root=challenge114.ROOT):
    path, digest, blobs = challenge114.verified(root, TAG, FILES, "challenge190.json")
    base = challenge184.wrap(challenge119.choice_player(blobs, TAG))
    models = flag_tempo.parse(*(blobs[name] for name in EXTRA))
    return path, PlannedTrial(
        secured_attack.Player(flag_tempo.Player(base, models)), digest
    )


def report(trial):
    return challenge119.report(trial, TAG)


if __name__ == "__main__":
    challenge114.serve(TAG, load, 18833, "volunteers190", report=report)
