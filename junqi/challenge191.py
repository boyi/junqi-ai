"""Opt-in flag relay challenge. Use prior ordering, with no rollout tie-break."""

from junqi import challenge114, challenge119, challenge184, challenge190
from junqi.search import flag_tempo, relay_guard, secured_attack
from junqi.web.service import PlannedTrial

TAG = "TACTIC-191"
FILES = challenge190.FILES


def load(root=challenge114.ROOT):
    path, digest, blobs = challenge114.verified(root, TAG, FILES, "challenge191.json")
    base = challenge184.wrap(challenge119.choice_player(blobs, TAG))
    models = flag_tempo.parse(*(blobs[name] for name in challenge190.EXTRA))
    player = secured_attack.Player(flag_tempo.Player(base, models))
    return path, PlannedTrial(relay_guard.Player(player), digest)


def report(trial):
    return challenge119.report(trial, TAG)


if __name__ == "__main__":
    challenge114.serve(TAG, load, 18835, "volunteers191", report=report)
