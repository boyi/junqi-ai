"""Opt-in TACTIC-182 challenge. Never mix participants or scores with 181."""

from junqi import challenge114, challenge119
from junqi.search import encircle, unblock
from junqi.search.advance140 import AdvancePlayer
from junqi.web.service import PlannedTrial

TAG = "TACTIC-182"


def load(root=challenge114.ROOT):
    path, trial = challenge119.load_choice(root, TAG, "challenge182.json")
    player = unblock.Player(encircle.Player(AdvancePlayer(trial.player)))
    return path, PlannedTrial(player, trial.digest)


def report(trial):
    return challenge119.report(trial, TAG)


if __name__ == "__main__":
    challenge114.serve(TAG, load, 18827, "volunteers182", report=report)
