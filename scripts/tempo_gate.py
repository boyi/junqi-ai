"""Reuse the 064P final-horizon confirmation on the augmented student."""

from pathlib import Path

import torch

from junqi.models.policy import load_actor
from junqi.search.tree import Search
from scripts.commitment_pairs import references, swaps
from scripts.pursuit_pairs import load
from scripts.search_arena import identical

DUELS = {"gate": ("gate", "base")}


def build(main: Path, out: Path):
    student = load(main)
    if "tempo_leaf065" in student:
        raise ValueError("already confirmed")
    model = dict(student, tempo_leaf065=True)
    Search(model)
    with out.open("xb") as f:
        torch.save(model, f)


def setup(base, main, gate, reference):
    global players, saved
    torch.set_num_threads(1)
    model = load(main)
    if "tempo_leaf065" in model or not identical(
        load(gate), dict(model, tempo_leaf065=True)
    ):
        raise ValueError("expected only the final-horizon check to change")
    if not identical(
        load(base),
        {k: t for k, t in model.items() if k not in ("contrast063", "tempo065")},
    ):
        raise ValueError("expected the frozen base")
    players = {"base": load_actor(base), "gate": load_actor(gate)}
    saved = references(reference)


def group(item):
    return swaps(item, players, saved, DUELS)
