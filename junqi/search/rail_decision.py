"""Cross-fitted continuation values for a two-stage decision to defend."""

from dataclasses import asdict, dataclass

from junqi.search.rail_gain import Value, fit

MODES = ("base", "first", "wait", "both", "economy", "single", "timing")


@dataclass(frozen=True)
class Policy:
    first: Value
    second: Value
    single: Value

    @classmethod
    def load(cls, raw):
        return cls(**{k: Value(**v) for k, v in raw.items()})

    def dump(self):
        return asdict(self)

    def accept(self, mode, x, prior):
        if prior not in ("", "0", "1"):
            raise ValueError("unexpected stage")
        if mode == "timing":
            return (self.second if prior else self.first).delta(x) > 0
        if mode == "single":
            return not prior and self.single.delta(x) > 0
        if mode == "economy":
            return prior != "1" and not x[-2]
        if mode not in MODES:
            raise ValueError("unknown defence mode")
        return (
            mode == "both"
            or (mode == "wait" and bool(prior))
            or (mode == "first" and not prior)
        )

    def decide(self, mode, nodes):
        key = ""
        for _ in range(2):
            if key not in nodes:
                break
            key += str(int(self.accept(mode, nodes[key]["x"], key)))
        return key.ljust(2, "0")


@dataclass(frozen=True)
class Example:
    group: int
    nodes: dict
    scores: dict

    def continuation(self, branch, second):
        node = self.nodes.get(branch)
        save = node is not None and second.delta(node["x"]) > 0
        return self.scores[branch + str(int(save))]


def regress(pairs):
    pairs = list(pairs)
    if not pairs:
        raise ValueError("missing training decisions")
    x, y = zip(*pairs, strict=True)
    return fit(x, y, False)


def later(train):
    return regress(
        (e.nodes[k]["x"], e.scores[k + "1"] - e.scores[k + "0"])
        for e in train
        for k in ("0", "1")
        if k in e.nodes
    )


def targets(train, folds=5):
    if folds < 2:
        raise ValueError("expected at least two folds")
    for index in range(folds):
        out = [e for e in train if e.group % folds == index]
        if not out:
            continue
        # Both openings with exchanged initiative and both possible child
        # decisions stay out of their own continuation model.
        second = later(e for e in train if e.group % folds != index)
        for e in out:
            yield e, e.continuation("1", second) - e.continuation("0", second)


def learn(train):
    active = [e for e in train if "" in e.nodes]
    first = regress((e.nodes[""]["x"], y) for e, y in targets(active))
    single = regress(
        (e.nodes[""]["x"], e.scores["10"] - e.scores["00"]) for e in active
    )
    return Policy(first, later(active), single)
