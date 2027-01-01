"""Local-only game and replay service. Never return a live opponent's setup."""

from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache
import json
import logging
from pathlib import Path
from random import SystemRandom
import secrets

from junqi._engine import Game
from junqi import human
from junqi.agents.baselines import rule
from junqi.agents.inference import probabilities
from junqi.envs.game import Memory, PIECES, deal, private_setup, replay, rotate
from junqi.models.policy import load_actor
from junqi.search.evidence import Evidence
from junqi.search.sampling import supported
from junqi.training.storage import records

OPTIONAL = {
    "TACTIC-062": Path(__file__).with_name("tactic062.pt"),
    "TACTIC-061": Path(__file__).with_name("tactic061.pt"),
    "TACTIC-051": Path(__file__).with_name("tactic051.pt"),
    "TACTIC-045": Path(__file__).with_name("tactic045.pt"),
    "TACTIC-044": Path(__file__).with_name("tactic044.pt"),
    "TACTIC-039": Path(__file__).with_name("tactic039.pt"),
    "TACTIC-037": Path(__file__).with_name("tactic037.pt"),
    "TACTIC-035": Path(__file__).with_name("tactic035.pt"),
    "TACTIC-020": Path(__file__).with_name("tactic020.pt"),
    "TACTIC-016": Path(__file__).with_name("tactic016.pt"),
    "TACTIC-014": Path(__file__).with_name("tactic014.pt"),
}
BUNDLED = {
    **{name: path for name, path in OPTIONAL.items() if path.is_file()},
    "TACTIC-012": Path(__file__).with_name("coverage.json"),
    "TACTIC-010": Path(__file__).with_name("tactic010.pt"),
    "TACTIC-009": Path(__file__).with_name("endgame.json"),
    "TACTIC-008": Path(__file__).with_name("clearance.json"),
    "TACTIC-007": Path(__file__).with_name("defended.json"),
    "TACTIC-006": Path(__file__).with_name("guarded.pt"),
    "TACTIC-005": Path(__file__).with_name("search.pt"),
    "TACTIC-004": Path(__file__).with_name("informed.pt"),
    "TACTIC-001": Path(__file__).with_name("tactical.pt"),
}


@lru_cache(12)
def model(path, mtime):
    return load_actor(path)


def distribution(name, v, files):
    if name == "rule":
        k = rule(v)
        return [int(j == k) for j in range(len(v.actions))]
    if name == "random":
        return [1 / len(v.actions)] * len(v.actions)
    path = files[name]
    return probabilities(model(path, path.stat().st_mtime_ns), v)


def frame(game, side, events, memory, reveal):
    board, moved, quiet = game.get_observation(side)
    if reveal:
        board = [x if side == 0 else -x for x in game.get_global_state()[0]]
    candidates = {i: sorted(ranks) for i, ranks in supported(Evidence(memory.history)).items()}
    if side:
        candidates = {59 - i: ranks for i, ranks in candidates.items()}
    return dict(
        side=side,
        cells=board,
        moved=moved,
        quiet=quiet,
        turn=game.current_player(),
        result=game.result(),
        events=events,
        beliefs=candidates,
    )


@dataclass(frozen=True)
class PlannedTrial:
    """Shared, stateless player and digest of the exact weights it loaded."""

    player: object
    digest: str


class Match:
    def __init__(self, side, first, opponent, *, trial=None):
        if side not in (0, 1) or first not in (0, 1):
            raise ValueError("请选择执棋方")
        self.side, self.first, self.opponent = side, first, opponent
        self.trial = trial
        self.pending = None
        layouts = ["random", "random"]
        rng = SystemRandom()
        if trial is not None or (
            opponent in BUNDLED
            and opponent in (
                "TACTIC-035", "TACTIC-037", "TACTIC-039", "TACTIC-044",
                "TACTIC-045", "TACTIC-051", "TACTIC-061", "TACTIC-062",
            )
        ):
            layouts[1 - side] = rng.choice(("screen", "reserve"))
        elif opponent in BUNDLED and opponent != "TACTIC-001":
            layouts[1 - side] = "screen"
        self.initial = deal(rng, "dev", *layouts)
        self.game = Game(self.initial, first)
        self.events = []
        self.setup = True
        self.entry = None
        self.record_error = False

    def move(self, action):
        event = self.game.step(tuple(action))
        self.events.append(event)
        for m in self.memories:
            m.push(event)

    def update(self, req, files):
        op = req["op"]
        if op == "swap" and self.setup:
            i, j = req["action"]
            if not all(0 <= x < 60 and self.initial[x] * (1 - 2 * self.side) > 0 for x in (i, j)):
                raise ValueError("只能交换自己的棋子")
            b = self.initial.copy()
            b[i], b[j] = b[j], b[i]
            try:
                self.game.reset(b, self.first)
            except ValueError:
                raise ValueError("军旗限大本营，地雷限后两排，炸弹禁前排") from None
            self.initial = b
        elif op == "begin" and self.setup:
            self.setup = False
            self.memories = [Memory(private_setup(self.initial, p), p, self.first) for p in (0, 1)]
            try:
                digest = self.trial.digest if isinstance(self.trial, PlannedTrial) else None
                self.entry = human.enroll(self, req, files, weights=digest)
                self.record_error = req.get("volunteer") is True and self.entry is None
            except OSError:
                self.record_error = True
                logging.warning("Could not start voluntary evaluation")
        elif op == "move" and not self.setup and self.game.current_player() == self.side:
            self.move(req["action"])
        elif op not in ("new", "show"):
            raise ValueError("当前无法执行该操作")
        if (
            not self.setup
            and not self.game.is_terminal()
            and self.game.current_player() != self.side
        ):
            if isinstance(self.trial, PlannedTrial):
                side = 1 - self.side
                action, pending = self.trial.player.step(
                    private_setup(self.initial, side),
                    side,
                    self.first,
                    tuple(map(tuple, self.events)),
                    self.pending,
                )
                self.move(action)  # step returns absolute coordinates
                self.pending = pending
            else:
                v = self.memories[1 - self.side].decision()
                scores = (
                    distribution(self.opponent, v, files)
                    if self.trial is None
                    else probabilities(self.trial, v)
                )
                k = max(range(len(scores)), key=scores.__getitem__)
                self.move(rotate(v.actions[k], 1 - self.side))
        mem = (
            Memory(private_setup(self.initial, self.side), self.side, self.first)
            if self.setup
            else self.memories[self.side]
        )
        reveal = self.game.is_terminal() and req.get("reveal", False)
        state = frame(self.game, self.side, self.events, mem, reveal)
        state.update(setup=self.setup, legal=[] if self.setup else self.game.get_legal_actions())
        if self.game.is_terminal():
            if self.entry and op in ("begin", "move"):
                try:
                    human.finish(self)
                except OSError:
                    self.record_error = True
                    logging.warning("Could not save completed voluntary game")
            # The browser can replay the public transcript locally. Only an
            # explicit post-game reveal includes hidden ranks in the opening.
            opening = [rank * (1 - 2 * self.side) for rank in self.initial]
            state["opening"] = [x if x >= 0 or reveal else -13 for x in opening]
        state["record_error"] = self.record_error
        return state


class Service:
    def __init__(self, root=Path("experiments"), *, trials=None):
        self.root = root
        self.trials = trials
        self.matches = OrderedDict()
        self.files, self.logs = {}, {}

    def catalog(self):
        self.files.clear()
        self.logs.clear()
        if self.trials is not None:
            # This separate evaluation process never catalogs replay directories.
            self.files.update({k: item[0] for k, item in self.trials.items()})
            return {"models": list(self.files), "logs": [], "pieces": PIECES}
        for folder in sorted(self.root.glob("*"), reverse=True):
            path = folder / "replay.jsonl"
            if not path.is_file():
                continue
            first = next(records(path), None)
            if not first or "events" not in first:
                continue
            self.logs[folder.name] = folder
            # A replay folder cannot install or replace a challenge checkpoint.
            if (
                folder.name not in OPTIONAL
                and folder.name not in ("TACTIC-082Q", "TACTIC-083", "TACTIC-084", "TACTIC-085", "TACTIC-086", "TACTIC-087", "TACTIC-088", "TACTIC-114")
                and (folder / "actor.pt").is_file()
            ):
                self.files[folder.name] = folder / "actor.pt"
        for name, path in BUNDLED.items():
            self.files.setdefault(name, path)
        return dict(models=[*self.files, "rule"], logs=list(self.logs), pieces=PIECES)

    def historical(self, folder, rec, side, files):
        name = rec["players"][side]
        if name in ("random", "rule"):
            return name
        if name in ("a", "b"):
            info = json.loads((folder / "evaluation.json").read_text())
            path = Path(info[name]).resolve()
            if not path.is_relative_to(self.root.resolve()) and path not in {
                model.resolve() for model in BUNDLED.values()
            }:
                return None
        else:
            version = rec["version"] if name == "current" else int(name[1:])
            path = folder / "versions" / f"{version}.pt"
            if not path.is_file() and name != "current":
                path = folder / "actor.pt"
        if not path.is_file():
            return None
        files["recorded"] = path
        return "recorded"

    @lru_cache(8)
    def read(self, name, game_id):
        folder = self.logs[name]
        rec = next((r for r in records(folder / "replay.jsonl") if r["game"] == game_id), None)
        if rec is None:
            raise ValueError("没有这一局")
        replay(rec)  # Full validation before enabling omniscient replay.
        samples = folder / "samples.jsonl"
        sample_map = (
            {s["history_end"]: s for s in records(samples) if s["game"] == game_id}
            if samples.is_file()
            else {}
        )
        return rec, sample_map

    def review(self, req):
        name, side = req["log"], req["side"]
        rec, samples = self.read(name, req["game"])
        total = len(rec["events"])
        pos = max(0, min(req["ply"], total))
        events = rec["events"][:pos]
        game = replay(rec, pos)
        mem = Memory(private_setup(rec["initial"], side), side, rec["first"])
        for event in events:
            mem.push(event)
        state = frame(game, side, events, mem, req.get("reveal", False))
        state.update(total=total, choices=[], audit=None)
        if pos < total and side == game.current_player():
            files = self.files.copy()
            original = self.historical(self.logs[name], rec, side, files)
            v = mem.decision()
            a = distribution(original, v, files) if original else [None] * len(v.actions)
            b = distribution(req["model"], v, files)
            chosen = rec["events"][pos][1:3]
            for action, before, after in zip(v.actions, a, b):
                move = list(rotate(action, side))
                state["choices"].append([move, before, after, move == chosen])
            if pos in samples:
                s = samples[pos]
                state["audit"] = dict(
                    before=s["before"],
                    after=s["after"],
                    advantage=s["advantage"],
                    contribution=s["updates"][0]["loss"] / s["updates"][0]["size"],
                )
        return state

    def handle(self, req):
        if req["op"] == "catalog":
            return self.catalog()
        if req["op"] == "review":
            return self.review(req)
        if req["op"] == "new":
            if req["model"] not in self.files and (
                self.trials is not None or req["model"] != "rule"
            ):
                raise ValueError("找不到模型")
            token = secrets.token_hex(16)
            trial = self.trials[req["model"]][1] if self.trials is not None else None
            match = Match(req["side"], req["first"], req["model"], trial=trial)
            if "formation" in req:
                # Only replace the player's own half, in bottom-seat coordinates.
                own = req["formation"]
                if (
                    not isinstance(own, list)
                    or len(own) != 30
                    or any(type(x) is not int or not 0 <= x <= 12 for x in own)
                ):
                    raise ValueError("布阵格式无效")
                if match.side:
                    match.initial[:30] = [-x for x in reversed(own)]
                else:
                    match.initial[30:] = own
                match.game.reset(match.initial, match.first)
            self.matches[token] = match
            if len(self.matches) > 64:
                self.matches.popitem(last=False)
        else:
            token = req["token"]
            if token not in self.matches:
                raise ValueError("对局已过期，请开始新局")
        state = self.matches[token].update(req, self.files)
        return dict(state, token=token)
