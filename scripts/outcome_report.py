"""Do better forecasts also score more points? A fork can affect each match once."""

import argparse
from pathlib import Path

import numpy as np

from junqi.search import quiet_tempo as tempo
from junqi.search import quiet_value as search
from scripts import outcome_games as games
from scripts.replan_eval import summary

read = games.report.read
PRIMARY = "4-four"


def valid(pair):
    p = np.asarray(pair, dtype=float)
    if (
        p.shape != (2, 3)
        or not np.all((p >= 0) & (p <= 1))
        or not np.allclose(p.sum(1), 1, rtol=0, atol=1e-6)
    ):
        raise ValueError("bad probabilities")
    return pair


def predictions(row):
    return {
        name + "-" + stage: valid(row["pred"][name][stage])
        for name in ("3", "4")
        for stage in ("direct", "two", "four")
    }


def prior(rows):
    if len(rows) != search.paired.COUNT or any(
        r[i] not in (0, 0.5, 1) for r in rows for i in range(2)
    ):
        raise ValueError("bad prior draws")
    return np.eye(3)[[[int(2 * r[i]) for i in range(2)] for r in rows]].mean(0).tolist()


def group(r):
    return r["group"], r["game"]


def same(a, b):
    return all(a[k] == b[k] for k in ("group", "game", "at", "offer"))


def load(
    part,
    source,
    labels,
    forecasts,
    legacy,
    verify=None,
    seed=search.SEED,
    policy=PRIMARY,
):
    names = games.GROUPS[part]
    rows = []
    preds = iter(read(forecasts))
    archive = iter(r for r in read(legacy) if r["group"] in names)
    checked = iter(read(verify)) if verify else None
    selected = lambda p: (r for r in read(p) if r["group"] in names)
    for key, g, r in zip(
        games.report.prev.schedule(names),
        selected(source),
        selected(labels),
        strict=True,
    ):
        if (
            key != (*group(g), g["board"], g["first"])
            or group(r) != group(g)
            or r["base"] != g["score"]
            or games.ev.arena.result(g["board"], g["first"], g["events"]) != r["base"]
        ):
            raise ValueError("different controls")
        if "at" in r:
            d = next(preds, None)
            old = next(archive, None)
            if (
                not d
                or not old
                or not same(r, d)
                or not same(r, old)
                or d["seed"] != seed
                or r["score"] not in (0, 0.5, 1)
            ):
                raise ValueError("misaligned forecast")
            t = r["at"]
            if g["events"][t][1:3] != r["offer"]["old"]:
                raise ValueError("wrong original move")
            if part == "fresh":
                h = r["suffix"]
                if (
                    h[0][1:3] != r["offer"]["move"]
                    or games.ev.arena.result(
                        g["board"], g["first"], g["events"][:t] + h
                    )
                    != r["score"]
                ):
                    raise ValueError("bad continuation")
            r["pred"] = {"150": prior(old["searched"]), **predictions(d)}
            r["hits"] = sum(
                tempo.capture(w[4], r["offer"]["old"][1]) for w in old["searched"]
            )
            r["ms"] = d["ms"]
        if checked is not None:
            c = next(checked, None)
            if not c or group(c) != group(r) or c.get("at") != r.get("at"):
                raise ValueError("wrong replay")
            if "at" in r:
                use = search.gain(r["pred"][policy]) > search.value.MARGIN
                if use != c["changed"] or c["score"] != r["score" if use else "base"]:
                    raise ValueError("replay disagrees")
        rows.append(r)
    for stream in (preds, archive, checked):
        if stream is not None and next(stream, None) is not None:
            raise ValueError("extra results")
    return rows


def metrics(y, p):
    targets = np.eye(3)[(y * 2).astype(int)]
    error = (p - targets) ** 2
    gain = np.array([search.gain(x) for x in p])
    return {
        "draws": round(float(p[:, :, 1].sum()), 2),
        "draw_brier": round(float(error[:, :, 1].mean()), 5),
        "brier": round(float(error.sum(2).mean()), 5),
        "mse": round(float(np.mean((gain - y[:, 1] + y[:, 0]) ** 2)), 5),
    }


def report(part, rows):
    ids = [i for i, r in enumerate(rows) if "at" in r]
    forks = [rows[i] for i in ids]
    base = np.array([r["base"] for r in rows], dtype=float)
    y = np.array([[r["base"], r["score"]] for r in forks])
    print(
        part,
        len(rows),
        "base",
        games.report.prev.record(base),
        "forks",
        len(ids),
        "draws",
        np.sum(y == 0.5),
    )
    if not ids:
        return
    print(
        "zero mse",
        np.mean((y[:, 0] - y[:, 1]) ** 2),
        "ms",
        np.quantile([r["ms"] for r in forks], [0.5, 0.95]),
    )
    for name in forks[0]["pred"]:
        p = np.asarray([r["pred"][name] for r in forks])
        gain = np.array([search.gain(x) for x in p])
        after = base.copy()
        use = gain > search.value.MARGIN
        after[ids] = np.where(use, y[:, 1], y[:, 0])
        print(
            name,
            metrics(y, p),
            "use",
            use.sum(),
            games.report.prev.record(after),
            summary(after, base, 4),
        )
        if name == PRIMARY:
            for r, a, b, d in zip(forks, y[:, 0], y[:, 1], gain, strict=True):
                if a != b and (
                    d > search.value.MARGIN or part == "fresh" or r["group"] == "150"
                ):
                    print(*group(r), r["at"] + 1, a, b, "estimate", round(d, 4))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("history", type=Path, nargs=4)
    parser.add_argument("--fresh", type=Path, nargs=5)
    parser.add_argument("--short", type=Path)
    a = parser.parse_args()
    print("armies", games.layouts())
    report("history", load("history", *a.history))
    if a.fresh:
        report("fresh", load("fresh", *a.fresh))
        if a.short:
            load("fresh", *a.fresh[:4], verify=a.short, policy="3-two")
            print("two-ply replays verified")
