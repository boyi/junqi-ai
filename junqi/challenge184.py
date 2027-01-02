"""Opt-in TACTIC-184 challenge. Never mix participants or scores with 182."""

from junqi import challenge114, challenge119
from junqi.search import encircle, pursuit_check, unblock
from junqi.search.advance140 import AdvancePlayer
from junqi.web.service import PlannedTrial

TAG = "TACTIC-184"


def load(root=challenge114.ROOT):
    path, trial = challenge119.load_choice(root, TAG, "challenge184.json")
    predictor = AdvancePlayer(trial.player)
    base = unblock.Player(encircle.Player(predictor))
    player = pursuit_check.Player(base, predictor, mode="double")
    return path, PlannedTrial(player, trial.digest)


def report(trial):
    return challenge119.report(trial, TAG)


if __name__ == "__main__":
    challenge114.serve(TAG, load, 18829, "volunteers184", report=report)
