"""Opt-in TACTIC-181 challenge. Never mix participants or scores with 180."""

from junqi import challenge114, challenge119
from junqi.search import encircle, mine_guard
from junqi.search.advance140 import AdvancePlayer
from junqi.web.service import PlannedTrial

TAG = "TACTIC-181"


def load(root=challenge114.ROOT):
    path, trial = challenge119.load_choice(root, TAG, "challenge181.json")
    player = mine_guard.Player(
        encircle.Player(AdvancePlayer(trial.player)), recheck=True
    )
    return path, PlannedTrial(player, trial.digest)


def report(trial):
    return challenge119.report(trial, TAG)


if __name__ == "__main__":
    challenge114.serve(TAG, load, 18826, "volunteers181", report=report)
