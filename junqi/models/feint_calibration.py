"""Post-hoc calibration of the two receiver estimates using our own known rank."""

import torch


def bins(readings, rank):
    if (
        readings.ndim != 2
        or readings.shape[1] != 2
        or rank.shape != (len(readings),)
        or not len(readings)
        or not ((readings >= 0) & (readings <= 1)).all()
        or not ((rank >= 2) & (rank <= 10) & (rank.long() == rank)).all()
    ):
        raise ValueError("invalid beliefs or moving ranks")
    return 10 * rank.long()[:, None] + (10 * readings).long().clamp(max=9)


def fit(readings, rank, target):
    index = bins(readings, rank)
    if (
        target.shape != readings.shape
        or not ((target >= 0) & (target <= 1.00001)).all()
        or (target.sum(1) > 1.00001).any()
    ):
        raise ValueError("invalid receiver labels")
    trial = readings.new_zeros(110, 2)
    counts = trial.scatter_add(0, index, torch.ones_like(readings))
    totals = trial.scatter_add(0, index, target.to(readings))
    return counts, totals


def apply(table, readings, rank):
    index = bins(readings, rank)
    n, total = (a.gather(0, index) for a in table)
    p = (total + 10 * readings) / (n + 10)
    return p / p.sum(1, keepdim=True).clamp_min(1)


def prefer(table, rank, forecasts):
    """Exploratory ranking among same-token, non-camp moves, original first."""
    ranks = forecasts.new_full((len(forecasts),), rank)
    threat = apply(table, forecasts[:, :2], ranks).sum(1)
    better = (
        (threat > threat[0])
        & (forecasts[:, 2] < forecasts[0, 2])
        & (forecasts[:, 3] < forecasts[0, 3])
    )
    if better.any():
        return int(forecasts[:, 3].masked_fill(~better, torch.inf).argmin())
    return 0
