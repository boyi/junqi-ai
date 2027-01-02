"""Opt-in TACTIC-180 challenge. Never mix participants or scores with 140."""

from junqi import challenge114, challenge119
from junqi.search.advance140 import AdvancePlayer
from junqi.search.encircle import Player
from junqi.web.service import PlannedTrial

TAG = "TACTIC-180"


def load(root=challenge114.ROOT):
    path, trial = challenge119.load_choice(root, TAG, "challenge180.json")
    return path, PlannedTrial(Player(AdvancePlayer(trial.player)), trial.digest)


def report(trial):
    return challenge119.report(trial, TAG)


if __name__ == "__main__":
    challenge114.serve(TAG, load, 18825, "volunteers180", report=report)
