"""Opt-in 119 challenge. Reproduce the AI's moves from both seats before scoring."""

from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

from junqi import challenge114, human
from junqi.envs.game import private_setup, rotate
from junqi.search.choice_attack import ChoicePlayer
from junqi.web.service import PlannedTrial

TAG = "TACTIC-119"
ROOT = challenge114.ROOT
CHOICE = "experiments/choice119.pt"
FILES = (*challenge114.FILES, CHOICE)


def load(root=ROOT):
    return load_choice(root, TAG, "challenge119.json")


def load_choice(root, tag, manifest_name):
    manifest, digest, blobs = challenge114.verified(root, tag, FILES, manifest_name)
    return manifest, PlannedTrial(choice_player(blobs, tag), digest)


def choice_player(blobs, tag):
    """Construct from the exact weights checked by the challenge loader."""
    with TemporaryDirectory() as folder:
        args = []
        for name in challenge114.FILES:
            path = Path(folder) / Path(name).name
            path.write_bytes(blobs[name])
            args.append(path)
        player = ChoicePlayer(*args, choice=BytesIO(blobs[CHOICE]))
    if player.nets[2] or player.retry:
        raise ValueError(f"unexpected {tag} policy")
    human.engine_version()
    return player


def reverse(event):
    side, i, j, result, red, black = event
    flags = [59 - x if x >= 0 else x for x in (black, red)]
    return (side ^ 1, 59 - i, 59 - j, result, *flags)


def verifier(player, tag=TAG):
    """Abort on any disagreement. Rotations are checks, never extra wins."""

    def check(record):
        side = 1 - record["side"]
        own = private_setup(record["initial"], side)
        first = record["first"]
        pending = [None, None]
        history = [[], []]
        count = 0
        for event in record["events"]:
            if event[0] == side:
                for swap in (0, 1):
                    action, pending[swap] = player.step(
                        own[::-1] if swap else own,
                        side ^ swap,
                        first ^ swap,
                        tuple(history[swap]),
                        pending[swap],
                    )
                    if rotate(action, swap) != tuple(event[1:3]):
                        raise ValueError(
                            f"{tag} decision did not reproduce in both seats"
                        )
                count += 1
            history[0].append(tuple(event))
            history[1].append(reverse(event))
        return {"verified_games": 1, "verified_ai_moves": count}

    return check


def report(trial, tag=TAG):
    from scripts.duel_report import summarize

    return summarize(
        human.directory(),
        tag,
        trial.digest,
        human.engine_version(),
        verify=verifier(trial.player, tag),
    )


if __name__ == "__main__":
    challenge114.serve(TAG, load, 18823, "volunteers119", report=report)
