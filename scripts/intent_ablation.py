"""Training-only attribution of the 085 features and auxiliary losses on prior sources."""

import argparse
from pathlib import Path

import torch
from torch.nn.functional import cross_entropy, mse_loss

from junqi.models.clearance_value import NAMES
from junqi.models.intent_value import SEEDS, Continuation, estimate, restore
from scripts.afterstate_pairs import load
from scripts.fit_intent import samples
from scripts.search_arena import identical


def attribution(x, y, z, *, forecast, classify, conditional):
    x = x.clone()
    if not forecast:
        # Same initialization and width in both arms. Excluded inputs are constants.
        x[:, len(NAMES) :] = 0
    members = []
    for seed in SEEDS:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            model = Continuation()
        model.mean.copy_(x.mean(0))
        model.scale.copy_(x.std(0, unbiased=False).clamp_min(0.15))
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0.03)
        for _ in range(10):
            logits, values, margin = model(x)
            loss = 0.2 * cross_entropy(logits, z) if classify else 0.0
            if conditional:
                loss = loss + mse_loss(values.gather(1, z[:, None]).squeeze(1), y)
            loss = loss + mse_loss(margin, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        members.append(dict(model.state_dict()))
    return members


def run(folder, checkpoint):
    torch.set_num_threads(1)
    x, y, z, a = samples(folder, "fit")
    u, v, w, b = samples(folder, "valid")
    if set(a) & set(b):
        raise ValueError("overlapping training sources")
    print("features classification conditional mse accepted up down total follow_brier")
    for forecast in (False, True):
        valid = u.clone()
        if not forecast:
            valid[:, len(NAMES) :] = 0
        for classify in (False, True):
            for conditional in (False, True):
                states = attribution(
                    x,
                    y,
                    z,
                    forecast=forecast,
                    classify=classify,
                    conditional=conditional,
                )
                if (
                    forecast
                    and classify
                    and conditional
                    and not identical(states, load(checkpoint))
                ):
                    raise ValueError("full attribution arm must reproduce 085")
                probs, g = estimate(restore(states), valid)
                points = v[g > 0]
                brier = float(mse_loss(probs[:, 2], (w == 2).float()))
                # Without either label-dependent loss the three branches have no semantics.
                print(
                    "all" if forecast else "base",
                    int(classify),
                    int(conditional),
                    round(float(mse_loss(g, v)), 6),
                    len(points),
                    int((points > 0).sum()),
                    int((points < 0).sum()),
                    float(points.sum()),
                    round(brier, 6) if classify else "-",
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("checkpoint", type=Path)
    run(**vars(parser.parse_args()))
