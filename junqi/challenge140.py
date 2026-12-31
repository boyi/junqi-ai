"""Opt-in TACTIC-140 challenge. Never mix participants or scores with 119."""

from junqi import challenge114, challenge119
from junqi.search.advance140 import AdvancePlayer
from junqi.web.service import PlannedTrial

TAG = "TACTIC-140"


def load(root=challenge114.ROOT):
    path, trial = challenge119.load_choice(root, TAG, "challenge140.json")
    return path, PlannedTrial(AdvancePlayer(trial.player), trial.digest)


def report(trial):
    return challenge119.report(trial, TAG)


if __name__ == "__main__":
    challenge114.serve(TAG, load, 18824, "volunteers140", report=report)
