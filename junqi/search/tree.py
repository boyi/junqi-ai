"""Single-observer search. Only the simulator sees a complete sampled board."""

from math import exp, sqrt
from random import Random
from zlib import crc32

import torch

from junqi._engine import Game
from junqi.envs.game import Memory, private_setup, rotate, view
from junqi.models.policy import encode
from junqi.search.endgame import endgame_prior
from junqi.search.evidence import ORIGINS, Evidence
from junqi.search.guard import Guard
from junqi.search.networks import Ranks, Value
from junqi.search.sampling import Sampler, opening


class Node:
    """PUCT statistics for one public event prefix, shared across hidden worlds."""

    def __init__(self, actions, prior):
        self.edges = [(a, p) for a, p in zip(actions, prior) if p > 0]
        self.visits = dict.fromkeys(actions, 0)
        self.total = dict.fromkeys(actions, 0.0)

    def select(self):
        scale = 1.25 * sqrt(1 + sum(self.visits.values()))

        def score(edge):
            a, p = edge
            return (self.total[a] + 0.5 + scale * p) / (1 + self.visits[a])

        move = max(self.edges, key=score)[0]
        self.visits[move] += 1
        return move


class Simulation:
    """Replay the public prefix to restore all referee state, including draws."""

    def __init__(self, initial, history):
        first = history[0][0] if history else 0
        self.game = Game(initial, first)
        self.opponent = Memory(private_setup(initial, 1), 1, first)
        for p, i, j, result, _, red, black in history:
            event = self.game.step((i, j))
            if event != [p, i, j, result, red, black]:
                raise ValueError("sample contradicts the public transcript")
            self.opponent.push(event)
        self.history = list(history)
        self.prefix = ()
        self.path = []

    def move(self, action):
        game = self.game
        side = game.current_player()
        i, j = rotate(action, side)
        board = game.get_observation(0)[0]
        event = game.step((i, j))
        self.opponent.push(event)
        own = board[j] if side else board[i]
        self.history.append((side, i, j, event[3], own, *event[4:]))
        self.prefix += (tuple(event),)

    def decision(self):
        if self.game.current_player():
            return self.opponent.decision()
        return view(0, self.game.get_observation(0), self.game.get_legal_actions(), self.history)


def evaluate(actor, sims, tree):
    """Use the opponent's own masked observation to model its greedy reply."""
    live = [s for s in sims if not s.game.is_terminal()]
    if not live:
        return
    away = live[0].game.current_player()
    views = [s.decision() for s in live]
    inputs = encode(views, informed=True).on(next(actor.parameters()).device)
    scores = actor(inputs).softmax(1).tolist()
    for sim, v, probs in zip(live, views, scores):
        if away:
            action = v.actions[max(range(len(v.actions)), key=probs.__getitem__)]
        else:
            if sim.prefix not in tree:
                tree[sim.prefix] = Node(v.actions, probs)
            node = tree[sim.prefix]
            action = node.select()
            sim.path.append((node, action))
        sim.move(action)


def estimates(search, sims):
    """Score terminal boards exactly and live simulations from the root side."""
    live = [sim for sim in sims if not sim.game.is_terminal()]
    if not live:
        values = iter(())
    elif search.leaf is not None:
        from junqi.models.leaf import GLOBAL, features

        # Each leaf is a simulation from a sampled army and the same
        # public prefix. The real opponent's setup is never an input.
        x = [features(*s.game.get_global_state(), s.history) for s in live]
        inputs = torch.tensor(x, dtype=torch.float32)
        logits, _ = search.leaf(inputs)
        # The two critics use the same perspective and terminal target.
        # Pool their log odds, without pricing a casualty twice.
        base = search.outcome(inputs[:, :, :GLOBAL])
        values = iter(((base + logits) * 0.5).sigmoid().tolist())
    else:
        boards = []
        for sim in live:
            board, turn, _ = sim.game.get_global_state()
            boards.append(board + [1 - 2 * turn])
        values = iter(search.value(torch.tensor(boards)).sigmoid().tolist())
    for sim in sims:
        if sim.game.is_terminal():
            value = (1 + sim.game.get_rewards()[0]) / 2
        else:
            value = next(values)
        yield value


class Search:
    """Paired root alternatives, sampled replies, then a second own decision."""

    # Optional per-instance experiment. Never pass sampled armies or referee state.
    root_adjustment = None

    @staticmethod
    def shortlist(v, ranked):
        return sorted(ranked, key=lambda a: (-round(ranked[a], 6), a))[:3]

    def __init__(self, payload):
        self.contain = payload.get("contain", False)
        if self.contain and payload["kind"] != "endgame":
            raise ValueError("containment requires endgame guards")
        self.returns = None
        self.exchange_odds = payload.get("exchange_odds", False)
        if "returns" in payload:
            from junqi.search.returns import ReturnNet

            self.returns = ReturnNet()
            self.returns.load_state_dict(payload["returns"])
            self.returns.eval()
        self.tracks = None
        if "tracks" in payload:
            from junqi.search.tracks import Tracks

            self.tracks = Tracks()
            self.tracks.load_state_dict(payload["tracks"])
            self.tracks.eval()
            self.use_trace = payload["use_trace"]
        self.joint = None
        if "joint" in payload:
            weights = torch.tensor(payload["joint"], dtype=torch.float32)
            if weights.shape != (9,) or not torch.isfinite(weights).all():
                raise ValueError("invalid flag and mine coefficients")
            self.joint = weights
        self.coverage = payload.get("coverage", False)
        self.raid = payload.get("raid", False)
        self.stratify = payload.get("stratify", False)
        if self.stratify and not (
            self.raid and self.coverage and payload["kind"] == "endgame" and self.joint is None
        ):
            raise ValueError("stratification needs endgame raid search without a layout model")
        self.paired = None
        self.confirm = payload.get("confirm", False)
        if type(self.confirm) is not bool or (self.confirm and "paired" not in payload):
            raise ValueError("confirmation requires a paired checkpoint")
        if "paired" in payload:
            from junqi.search.paired import PairedValue

            if not (
                self.raid and self.coverage and self.contain and self.joint is None
                and not self.stratify and self.returns is None and not self.exchange_odds
            ):
                raise ValueError("paired value requires the 016 search")
            self.margin = float(payload["paired_margin"])
            if not 0 <= self.margin <= 1:
                raise ValueError("invalid paired margin")
            self.paired = PairedValue()
            self.paired.load_state_dict(payload["paired"])
            self.paired.eval()
        self.defences = None
        if "defences" in payload:
            from junqi.search.defences import DefenceNet

            if not (self.confirm and payload.get("intercept")):
                raise ValueError("defence comparison requires a confirmed 019 policy")
            self.defences = DefenceNet()
            self.defences.load_state_dict(payload["defences"])
            self.defences.eval()
        self.relay = payload.get("relay", False)
        if type(self.relay) is not bool or (self.relay and self.defences is None):
            raise ValueError("relay search requires a 020 defence policy")
        self.balanced = payload.get("balanced", False)
        if type(self.balanced) is not bool or (self.balanced and not self.relay):
            raise ValueError("balanced sampling requires a 021 relay policy")
        self.pooled = payload.get("pooled", False)
        if type(self.pooled) is not bool or (self.pooled and not self.balanced):
            raise ValueError("pooled evaluation requires a 022 balanced policy")
        self.forcing = payload.get("forcing", False)
        self.conditional = payload.get("conditional", False)
        if type(self.forcing) is not bool or (self.forcing and not self.pooled):
            raise ValueError("forcing search requires a 023 pooled policy")
        if type(self.conditional) is not bool or (self.conditional and not self.forcing):
            raise ValueError("conditional attacks require forcing search")
        self.blockade = payload.get("blockade", False)
        if type(self.blockade) is not bool or (self.blockade and not self.conditional):
            raise ValueError("blockade follow-up requires conditional attacks")
        self.temper = self.coverage or payload.get("temper", False)
        self.intercept = payload.get("intercept", False)
        self.reranker = None
        if "reranker" in payload:
            from junqi.search.rerank import MoveNet

            self.reranker = MoveNet()
            self.reranker.load_state_dict(payload["reranker"])
            self.reranker.eval()
        self.verify = payload.get("verify035", False)
        self.endgame = payload["kind"] == "endgame"
        if type(self.verify) is not bool or (self.verify and not self.endgame):
            raise ValueError("final tactical checks require an endgame search")
        self.rescue = payload.get("rescue036", False)
        if type(self.rescue) is not bool or (self.rescue and not self.verify):
            raise ValueError("continuous defence requires final tactical checks")
        self.committed = payload.get("commit036", False)
        if type(self.committed) is not bool or (self.committed and not self.rescue):
            raise ValueError("defence commitments require 036")
        self.material = None
        if "exchange037" in payload:
            from junqi.search.exchange import values

            if not (self.verify and self.coverage):
                raise ValueError("material exchange needs 035 search")
            self.material = values(payload["exchange037"])
            self.strength = float(payload["strength037"])
            if not 0 < self.strength <= 8:
                raise ValueError("invalid exchange strength")
        self.counter = float(payload.get("counter039", 0))
        if not 0 <= self.counter <= 1 or (
            self.counter and (not self.committed or self.material is None)
        ):
            raise ValueError("counterattack estimate requires 037 and a fraction in [0, 1]")
        self.extend = payload.get("extend040", False)
        if type(self.extend) is not bool or (self.extend and self.counter != 1):
            raise ValueError("extended defence requires 039")
        self.field = None
        if "field040" in payload:
            from junqi.search.minefield import weights as field_weights

            self.field = field_weights(payload["field040"])
            self.share = float(payload["share040"])
            if self.counter != 1 or self.joint is not None or not 0 < self.share < 1:
                raise ValueError("minefield requires 039 and an interior share")
        self.advantage = None
        if "advantage044" in payload:
            from junqi.search.advantage import model

            if (
                not self.extend
                or self.joint is not None
                or self.field
                or "probe041" in payload
                or "mobility043" in payload
            ):
                raise ValueError("advantage requires extended 039 alone")
            self.advantage = model(payload["advantage044"], payload["margin044"])
        self.replies = None
        if "replies045" in payload:
            from junqi.models.continuation import restore

            if self.advantage is None:
                raise ValueError("distilled replies require paired advantage")
            self.replies = restore(payload["actor"], payload["replies045"])
        self.posterior = None
        if "posterior046" in payload:
            from junqi.search.posterior import load

            if self.replies is None:
                raise ValueError("posterior requires distilled replies")
            self.posterior = load(payload["posterior046"])
        self.outcome = None
        if "outcome047" in payload:
            from junqi.models.outcome import restore as restore_outcome

            if self.posterior is None:
                raise ValueError("outcome comparison requires the 046 posterior")
            self.outcome = restore_outcome(payload["outcome047"])
        self.contact = None
        if "contact048" in payload:
            from junqi.models.contact import restore as restore_contact

            if self.outcome is None or self.material is None:
                raise ValueError("contact requires 047 with exchange values")
            self.contact = restore_contact(payload["contact048"])
        self.protect_contact = payload.get("protect_contact048", False)
        if type(self.protect_contact) is not bool or (self.protect_contact and self.contact is None):
            raise ValueError("contact protection requires 048")
        self.stable_sampling = payload.get("stable050", False)
        if type(self.stable_sampling) is not bool or (self.stable_sampling and self.contact is None):
            raise ValueError("stable sampling requires 048")
        self.cover = None
        if "cover049" in payload:
            from junqi.models.cover import restore as restore_cover

            if self.contact is None or self.protect_contact:
                raise ValueError("cover requires unprotected 048")
            self.cover = restore_cover(payload["cover049"])
        self.engineer = payload.get("engineer050", False)
        if type(self.engineer) is not bool or (
            self.engineer and (self.cover is None or not self.stable_sampling)
        ):
            raise ValueError("engineer recheck requires stable 049")
        self.leaf = None
        if "leaf051" in payload:
            from junqi.models.leaf import restore as restore_leaf

            if self.cover is None or not self.stable_sampling or self.engineer:
                raise ValueError("leaf evaluation requires the 050 control")
            self.leaf = restore_leaf(payload["leaf051"])
        self.formation = None
        if "formation052" in payload:
            from junqi.models.formation import restore as restore_formation

            if self.leaf is None:
                raise ValueError("formation model requires the 051 leaf critic")
            self.formation = restore_formation(payload["formation052"])
        if "army053" in payload:
            from junqi.models.army import Army
            from junqi.models.formation import restore_into
            from junqi.search.habits import Habit

            if self.formation is not None or self.leaf is None:
                raise ValueError("army needs 051 without a second formation model")
            self.formation = restore_into(Army(), payload["army053"])
            self.habit = Habit()
        self.conditional_rear = payload.get("conditional054", False)
        if type(self.conditional_rear) is not bool or (
            self.conditional_rear and "army053" not in payload
        ):
            raise ValueError("conditional evaluation requires 053")
        self.confirm_rear = payload.get("confirm_rear054", False)
        if type(self.confirm_rear) is not bool or (self.confirm_rear and not self.conditional_rear):
            raise ValueError("rear confirmation requires 054")
        self.keep_mobile = payload.get("keep_mobile054", False)
        if type(self.keep_mobile) is not bool or (self.keep_mobile and "army053" not in payload):
            raise ValueError("mobility preservation requires 053")
        self.contest = None
        if "contest055" in payload:
            from junqi.models.contest import Contest
            from junqi.models.formation import restore_into

            if not self.keep_mobile or self.conditional_rear:
                raise ValueError("contest requires the 054H control")
            self.contest = restore_into(Contest(), payload["contest055"])
        positive = payload.get("positive055", False)
        if type(positive) is not bool or (positive and self.contest is None):
            raise ValueError("positive threshold requires the 055 critic")
        self.contest_margin = 0.0 if positive else 0.05
        self.camp_route = payload.get("camp_route055", False)
        if type(self.camp_route) is not bool or (
            self.camp_route and (self.contest is None or positive)
        ):
            raise ValueError("camp route requires the 055 control")
        self.last_exit = payload.get("last_exit057")
        if "last_exit057" in payload and (
            self.last_exit not in ("exact", "cautious", "forced")
            or not self.keep_mobile
            or self.conditional_rear
            or self.contest is not None
        ):
            raise ValueError("last-exit check requires the 054H control")
        self.opportunity = None
        self.replace_ranks = False
        if "opportunity058" in payload:
            from junqi.models.formation import restore_into
            from junqi.models.opportunity import RankNet

            if (
                not self.keep_mobile or self.last_exit or self.contest is not None
                or self.conditional_rear or not self.stable_sampling
                or type(payload.get("replace058")) is not bool
            ):
                raise ValueError("opportunity model requires the 054H control")
            self.opportunity = restore_into(RankNet(), payload["opportunity058"])
            self.replace_ranks = payload["replace058"]
        elif "replace058" in payload:
            raise ValueError("missing opportunity model")
        self.protect_ties = payload.get("protect058", False)
        if "protect058" in payload and (
            self.opportunity is None or self.replace_ranks or type(self.protect_ties) is not bool
        ):
            raise ValueError("tie protection requires selective opportunity model")
        self.pursuit = None
        if "pursuit059" in payload or "extend059" in payload:
            from junqi.models.formation import restore_into
            from junqi.models.pursuit import network

            if not self.protect_ties or type(payload.get("extend059")) is not bool:
                raise ValueError("pursuit requires the 058S control and a boolean mode")
            self.pursuit = restore_into(network(), payload.get("pursuit059"))
            self.follow_raid = payload["extend059"]
        self.clear_raid = "clear059" in payload
        if self.clear_raid and (
            self.pursuit is None or payload["clear059"] is not True
        ):
            raise ValueError("clear approach requires pursuit")
        self.arsenal = None
        if "arsenal060" in payload:
            from junqi.models.arsenal import Arsenal
            from junqi.models.formation import restore_into

            if self.pursuit is None or not self.follow_raid or self.clear_raid:
                raise ValueError("arsenal requires unmodified 059 rollouts")
            self.arsenal = restore_into(Arsenal(), payload["arsenal060"])
        self.ablate_arsenal = payload.get("product060", False)
        if "product060" in payload and (
            self.arsenal is None or self.ablate_arsenal is not True
        ):
            raise ValueError("product control requires arsenal")
        self.engagement = None
        if "engagement061" in payload:
            from junqi.models.engagement import Engagement
            from junqi.models.formation import restore_into

            if self.arsenal is None or self.ablate_arsenal:
                raise ValueError("engagement requires the 060 control")
            self.engagement = restore_into(Engagement(), payload["engagement061"])
        self.recheck_entry = payload.get("recheck061", False)
        if "recheck061" in payload and (
            self.recheck_entry is not True or self.engagement is None
        ):
            raise ValueError("entry recheck requires the engagement network")
        self.commitment = None
        if "commitment062" in payload:
            from junqi.models.commitment import Commitment
            from junqi.models.formation import restore_into

            direct = payload.get("direct062", False)
            if self.engagement is None or self.recheck_entry or type(direct) is not bool:
                raise ValueError("commitment requires an unmodified 061")
            self.commitment = restore_into(
                Commitment(direct=direct), payload["commitment062"]
            )
        elif "direct062" in payload:
            raise ValueError("direct comparison requires commitment")
        self.contrast = None
        if "contrast063" in payload:
            from junqi.models.contrast import ContrastValue
            from junqi.models.formation import restore_into

            if (
                self.engagement is None
                or self.recheck_entry
                or self.commitment is not None
            ):
                raise ValueError("contrast value requires an unmodified 061")
            self.contrast = restore_into(ContrastValue(), payload["contrast063"])
        self.confirm_contrast = payload.get("confirm063", False)
        if "confirm063" in payload and (
            self.confirm_contrast is not True or self.contrast is None
        ):
            raise ValueError("confirmation requires a contrast model")
        self.entry_replies = None
        if "entry_replies064" in payload:
            from junqi.models.entry_replies import restore as restore_entry_replies

            if self.contrast is None or self.confirm_contrast:
                raise ValueError(
                    "entry replies require the original paired value model"
                )
            self.entry_replies = restore_entry_replies(payload["entry_replies064"])
        self.entry_leaf_check = False
        if "entry_evidence064" in payload:
            mode = payload["entry_evidence064"]
            if (
                mode not in ("ranks", "leaf")
                or self.entry_replies is None
                or self.entry_replies.local
            ):
                raise ValueError("entry evidence requires the route-aware model")
            self.entry_replies.exact = True
            self.entry_leaf_check = mode == "leaf"
        if "tempo065" in payload:
            from junqi.models.tempo import restore as restore_tempo

            params = payload["tempo065"]
            if (
                self.contrast is None
                or self.confirm_contrast
                or self.entry_replies is not None
                or not isinstance(params, dict)
                or set(params) != {"augmented", "state"}
                or type(params["augmented"]) is not bool
            ):
                raise ValueError("tempo requires the original paired value model")
            self.entry_replies = restore_tempo(params["state"])
        if "tempo_leaf065" in payload:
            if (
                payload["tempo_leaf065"] is not True
                or "tempo065" not in payload
                or not payload["tempo065"]["augmented"]
            ):
                raise ValueError("tempo leaf check requires the augmented policy")
            self.entry_leaf_check = True
        if "bounds066" in payload:
            from junqi.models.bounds import restore as restore_bounds

            if "tempo065" not in payload or payload["tempo065"]["augmented"]:
                raise ValueError("bounded value requires the 065S reply policy")
            self.contrast = restore_bounds(self.contrast, payload["bounds066"])
        self.recapture = None
        if "recapture067" in payload:
            from junqi.models.recapture import restore as restore_recapture

            if payload.get("bounds066", {}).get("mode") != "mixture":
                raise ValueError("recapture requires the learned 066 value")
            self.recapture = restore_recapture(payload["recapture067"])
        self.breadth = None
        if "breadth068" in payload:
            from junqi.models.breadth import restore as restore_breadth

            if self.recapture is None or self.recapture[0] != "average":
                raise ValueError("breadth requires the averaged 067 reply policy")
            self.breadth = restore_breadth(payload["breadth068"])
        self.refuge = payload.get("refuge072")
        if "refuge072" in payload:
            from junqi.search.refuge import MODES

            if (
                self.refuge not in MODES
                or self.engagement is None
                or self.recheck_entry
                or self.commitment is not None
                or self.contrast is not None
                or "threats069" in payload
                or "staging070" in payload
                or "shelter071" in payload
            ):
                raise ValueError("refuge requires a single mode on the 061 control")
        self.shelter = None
        if "shelter071" in payload:
            from junqi.search.shelter import restore as restore_shelter

            if (
                self.engagement is None
                or self.recheck_entry
                or self.commitment is not None
                or self.contrast is not None
                or "threats069" in payload
                or "staging070" in payload
            ):
                raise ValueError("shelter requires the 061 control")
            self.shelter = restore_shelter(payload["shelter071"])
        self.staging = None
        if "staging070" in payload:
            from junqi.search.staging import restore as restore_staging

            if (
                self.engagement is None
                or self.recheck_entry
                or self.commitment is not None
                or self.contrast is not None
                or "threats069" in payload
            ):
                raise ValueError("bomb staging requires the 061 control")
            self.staging = restore_staging(payload["staging070"])
        self.threats = payload.get("threats069")
        if "threats069" in payload:
            if self.threats == "defence":
                if (
                    self.engagement is None
                    or self.recheck_entry
                    or self.commitment is not None
                    or self.contrast is not None
                ):
                    raise ValueError("defensive comparison requires the 061 control")
            elif (
                self.threats not in ("remote", "full")
                or not self.breadth
                or self.breadth[0] != "guarded"
            ):
                raise ValueError("reply verification requires guarded 068S")
        self.keep_capture = bool(payload.get("keep_capture044", False))
        if self.keep_capture and self.advantage is None:
            raise ValueError("keeping a capture requires advantage")
        self.afterstate = None
        if "afterstate075" in payload:
            from junqi.models.afterstate import restore as restore_afterstate

            if self.engagement is None or self.recheck_entry or any(
                option is not None for option in (
                    self.commitment, self.contrast, self.threats,
                    self.staging, self.shelter, self.refuge,
                )
            ):
                raise ValueError("afterstate scoring requires the 061 control")
            self.afterstate = restore_afterstate(payload["afterstate075"])
        self.resample = payload.get("resample076", False)
        if "resample076" in payload and (
            self.resample is not True or self.afterstate is None or not self.coverage
        ):
            raise ValueError("root resampling requires a 075 critic and coverage")
        self.shield = None
        self.shield_prior = payload.get("shield_prior077", False)
        if "shield077" in payload:
            from junqi.models.shield import restore as restore_shield

            if self.engagement is None or self.recheck_entry or any(
                option is not None for option in (
                    self.commitment, self.contrast, self.threats, self.staging,
                    self.shelter, self.refuge, self.afterstate, self.joint, self.field,
                )
            ):
                raise ValueError("shield search requires the 061 control")
            self.shield = restore_shield(payload["shield077"])
        if "shield_prior077" in payload and (
            self.shield is None or self.shield_prior is not True
        ):
            raise ValueError("prior control requires the 077 model")
        self.conversion = None
        self.conversion_prior = payload.get("conversion_prior078", False)
        if "conversion078" in payload:
            from junqi.models.conversion import restore as restore_conversion

            if self.engagement is None or self.pursuit is None or self.recheck_entry or any(
                option is not None for option in (
                    self.commitment, self.contrast, self.threats, self.staging,
                    self.shelter, self.refuge, self.afterstate, self.joint, self.field,
                    self.shield,
                )
            ):
                raise ValueError("deadline search requires the 061 control")
            self.conversion = restore_conversion(payload["conversion078"])
        if "conversion_prior078" in payload and (
            self.conversion is None or self.conversion_prior is not True
        ):
            raise ValueError("prior control requires the 078 model")
        self.secure_draw = payload.get("secure_draw078", False)
        if "secure_draw078" in payload and (
            self.secure_draw is not True or self.conversion is None or self.conversion_prior
        ):
            raise ValueError("secure draws require the full 078 model")
        self.loss_floor = payload.get("loss_floor078", False)
        if "loss_floor078" in payload and (
            self.loss_floor is not True or not self.secure_draw
        ):
            raise ValueError("loss floor requires secure draws")
        self.swing = None
        self.preference = None
        if "swing079" in payload or "preference080" in payload:
            if "swing079" in payload and "preference080" in payload:
                raise ValueError("choose one paired search model")
            if self.engagement is None or self.pursuit is None or self.recheck_entry or any(
                option is not None for option in (
                    self.commitment, self.contrast, self.threats, self.staging,
                    self.shelter, self.refuge, self.afterstate, self.joint, self.field,
                    self.shield, self.conversion,
                )
            ):
                raise ValueError("paired search requires the 061 control")
            if "preference080" in payload:
                from junqi.models.preference import restore as restore_preference

                self.preference = restore_preference(payload["preference080"])
            else:
                from junqi.models.swing import restore as restore_swing

                self.swing = restore_swing(payload["swing079"])
        self.preserve_draw = payload.get("preserve_draw080", False)
        if "preserve_draw080" in payload and (
            self.preserve_draw is not True or self.preference is None
        ):
            raise ValueError("sealed flag protection requires the preference model")
        self.protect_retreat = payload.get("protect_retreat080", False)
        if "protect_retreat080" in payload and (
            self.protect_retreat is not True or not self.preserve_draw
        ):
            raise ValueError("retreat protection requires the sealed flag model")
        self.confirm_draw = payload.get("confirm_draw079", False)
        if "confirm_draw079" in payload and (
            self.confirm_draw is not True or self.swing is None
        ):
            raise ValueError("draw confirmation requires the paired model")
        self.mobility = None
        if "mobility043" in payload:
            from junqi.search.mobility import load

            if not self.extend or self.joint is not None or self.field or "probe041" in payload:
                raise ValueError("mobility requires extended 039 without a probe or minefield")
            self.mobility = load(payload["mobility043"], payload["scale043"])
        self.probe = None
        self.balanced_probe = payload.get("balanced041", False)
        if type(self.balanced_probe) is not bool or (self.balanced_probe and "probe041" not in payload):
            raise ValueError("balanced probes require probe weights")
        if "probe041" in payload:
            from junqi.search.probe import weights as probe_weights

            if self.counter != 1 or self.field is not None or self.joint is not None:
                raise ValueError("probe requires the 039 rank predictions")
            self.probe = probe_weights(payload["probe041"])
        self.flag_route = self.endgame and payload.get("flag_route", False)
        self.clearance = self.endgame or payload["kind"] == "clearance"
        self.defended = self.clearance or payload["kind"] == "defended"
        self.guarded = self.defended or payload["kind"] == "guarded"
        self.ranks = Ranks()
        if self.guarded:
            from junqi.search.position import SpatialValue

            self.value = SpatialValue()
        else:
            self.value = Value()
        for name in ("ranks", "value"):
            model = getattr(self, name)
            model.load_state_dict(payload[name])
            model.eval()

    def backup(self, sims, early=None):
        for k, (sim, value) in enumerate(zip(sims, estimates(self, sims), strict=True)):
            if early is not None and not sim.game.is_terminal():
                # Average two estimates of the same outcome, never double count a capture.
                value = 0.5 * (early[k] + value)
            for node, move in sim.path:
                node.total[move] += value

    @torch.no_grad()
    def distribution(self, evidence, history):
        tokens = torch.tensor([evidence.features()])
        logits = self.ranks(tokens)
        if self.tracks is not None:
            from junqi.search.tracks import infer

            logits = infer(self.tracks, tokens, logits, history if self.use_trace else None)
        return logits[0].softmax(-1)

    @torch.no_grad()
    def baseline_move(self, actor, v):
        from junqi.agents.inference import neural_prior

        weights = self.refine(actor, v, neural_prior(actor, v), allow_rescue=False)
        return v.actions[weights.index(max(weights))]

    @torch.no_grad()
    def refine(self, actor, v, prior, *, allow_rescue=True):
        result = self.before_route(actor, v, prior, allow_rescue)
        if self.opportunity is not None and allow_rescue:
            from junqi.search.opportunity import reconsider

            result = reconsider(self, actor, v, result, prior)
            if self.pursuit is not None:
                from junqi.search.pursuit import reconsider as pursuit

                if self.recheck_entry:
                    from junqi.search.entry import needs_recheck, reference

                    if needs_recheck(v, result):
                        return reference(self).refine(actor, v, prior)
                result = pursuit(self, actor, v, result)
                if self.refuge is not None:
                    from junqi.search.refuge import reconsider as refuge

                    return refuge(self, v, result, prior, actor=actor)
                if self.shelter is not None:
                    from junqi.search.shelter import reconsider as shelter

                    return shelter(actor, v, result, prior)
                if self.staging is not None:
                    from junqi.search.staging import reconsider as stage

                    return stage(actor, v, result, prior)
                if self.threats == "defence":
                    from junqi.search.threats import reconsider as defend

                    return defend(actor, v, result)
                if self.contrast is not None:
                    from junqi.search.contrast import reconsider as pair

                    return pair(actor, v, result, prior)
                if self.commitment is not None:
                    from junqi.search.commitment import reconsider as commit

                    return commit(actor, v, result, prior)
                if self.preference is not None:
                    from junqi.search.preference import reconsider as prefer

                    proposal = prefer(self, v, result, prior)
                    if self.preserve_draw:
                        from junqi.search.sealed_flag import preserve

                        proposal = preserve(v, result, proposal)
                    if self.protect_retreat:
                        from junqi.search.retreat import reconsider as retreat

                        return retreat(v, result, proposal)
                    return proposal
                if self.swing is not None:
                    from junqi.search.swing import reconsider as compare

                    proposal = compare(self, v, result, prior)
                    if self.confirm_draw and proposal is not result:
                        from junqi.search.draw_confirmation import confirm

                        return confirm(actor, v, result, proposal)
                    return proposal
                if self.conversion is not None and v.quiet >= 68:
                    if self.loss_floor:
                        from junqi.search.loss_floor import reconsider as deadline
                    elif self.secure_draw:
                        from junqi.search.secure_draw import reconsider as deadline
                    else:
                        from junqi.search.deadline import reconsider as deadline

                    return deadline(self, v, result, prior)
                return result
            return result
        if self.last_exit and allow_rescue:
            from junqi.search.blockade import reconsider

            return reconsider(v, result, prior, self.last_exit)
        if self.camp_route and allow_rescue:
            from junqi.search.route import reconsider

            return reconsider(self, actor, v, result)
        return result

    def before_route(self, actor, v, prior, allow_rescue):
        result = self._root(actor, v, prior, allow_rescue)
        if self.keep_mobile and allow_rescue:
            from junqi.search.headquarters import reconsider

            result = reconsider(v, result, prior)
            if self.contest is not None:
                from junqi.search.contest import reconsider as contest

                return contest(self, v, result)
        return result

    def _root(
        self,
        actor,
        v,
        prior,
        allow_rescue,
        revised=None,
        *,
        substitute=False,
        on_comparison=None,
    ):
        raw_prior = prior
        threshold = 0.08 * max(prior)
        if not self.guarded and sum(p >= threshold for p in prior) < 2:
            return prior
        evidence = Evidence(v.history, stable_sampling=self.stable_sampling)
        raw = self.distribution(evidence, v.history)
        if self.engagement is not None and revised is None:
            from junqi.models.engagement import posterior

            raw = posterior(self, v, evidence, raw)
        joint = None
        if self.joint is not None:
            from junqi.search.joint import Joint

            joint = Joint(evidence, raw, self.joint)
        elif self.shield is not None and allow_rescue and revised is None and not substitute:
            from junqi.search.shield import propose

            joint = propose(self.shield, v, evidence, raw, prior_only=self.shield_prior)
        pred = joint.rows if joint else raw.tolist()
        if revised is not None:
            pred = revised
        guard = by_cell = risks = None
        if self.guarded:
            guard = Guard(v, evidence)
            if self.field:
                from junqi.search.minefield import blend, relevant

                if relevant(v, guard):
                    pred = blend(evidence, pred, self.field, self.share)
            if substitute:
                from junqi.search.opportunity import predict

                pred = predict(v, evidence, self.opportunity)
            breaches = set() if self.intercept else None
            rows = dict(zip(ORIGINS, pred, strict=True))
            by_cell = {x: rows[t] for x, t in evidence.at.items()}
            risks = guard.exposure(v, by_cell, breaches=breaches)
            # Soften the actor, leaving the cost of exposing the flag and
            # the tactical preferences for mines and camps at full strength.
            if self.temper:
                prior = [sqrt(p) for p in prior]
            prior = guard.adjust(
                v, prior, evidence, pred,
                defend=self.defended, clearance=self.clearance,
                flag_route=self.flag_route, risks=risks,
            )
            if self.endgame:
                prior = endgame_prior(v, guard, prior, by_cell, breaches=breaches)
            if self.reranker is not None and not (guard.forced or guard.danger):
                from junqi.search.rerank import rerank

                prior = rerank(self.reranker, v, by_cell, risks, prior)
        args = (actor, v, prior, evidence, pred, joint, guard, by_cell, risks)
        result = self._search(*args)
        if self.resample and allow_rescue:
            from junqi.search.resample import combine

            result = combine(result, lambda tag: self._search(*args, tag=tag))
        contained = self.contain and 24 <= v.quiet <= 67
        if contained:
            from junqi.search.containment import reconsider

            result = reconsider(v, result, evidence, guard, by_cell, risks)
        elif self.paired is not None:
            from junqi.search.paired import rescore

            result = rescore(self.paired, self.margin, actor, v, result, evidence, pred, guard)
        if self.defences is not None and not contained:
            from junqi.search.defences import rescore as reconsider_defence

            result = reconsider_defence(
                self.defences, self.value, v, raw_prior, result, evidence, pred, guard, breaches,
                relay=self.relay, balanced=self.balanced, pooled=self.pooled,
            )
        if self.forcing:
            from junqi.search.attack import rescore as attack

            result = attack(
                v, result, evidence, pred, guard, breaches,
                conditional=self.conditional, blockade=self.blockade,
            )
        before = None
        if self.verify:
            from junqi.search.safety import correct

            result = correct(v, result, raw_prior, guard=guard, breaches=breaches)
            result = self._finalize(actor, v, guard, pred, raw_prior, result, allow_rescue)
            if self.advantage and allow_rescue:
                from junqi.search.advantage import reconsider as compare_returns

                if on_comparison is not None:
                    before = tuple(result)
                result = compare_returns(
                    actor, v, evidence, pred, guard, result, self.advantage,
                    keep_capture=self.keep_capture,
                )
        # First reproduce the incumbent decision, including pending defences.
        # Re-evaluate at most once, preserving the original rescue baseline.
        if self.posterior is not None and allow_rescue and revised is None:
            from junqi.search.posterior import eligible, update

            move = v.actions[result.index(max(result))]
            rows, alternative = pred, None
            if eligible(v, guard, move):
                rows = update(
                    v, evidence, pred, self.posterior, require_breach=self.outcome is None
                )
                if rows is not pred:
                    proposal = self._root(actor, v, raw_prior, allow_rescue, rows)
                    if self.outcome is None:
                        return proposal
                    alternative = v.actions[proposal.index(max(proposal))]
            if self.outcome is not None:
                from junqi.search.horizon import reconsider as compare_outcomes

                ranked = result
                result = compare_outcomes(
                    actor, v, evidence, guard, pred, rows, result, alternative
                )
                # A local observer can inspect this same pair without changing the
                # actor or patching a module shared with the opponent. Exclude
                # revised posteriors and their separate alternative proposals.
                if before is not None and rows is pred and not substitute:
                    on_comparison(
                        evidence, pred, guard, before, tuple(ranked), tuple(result)
                    )
                if self.contact is not None and rows is pred:
                    from junqi.search.contact import reconsider as check_contact

                    result = check_contact(actor, v, evidence, guard, pred, result)
                    if self.cover is not None:
                        from junqi.search.cover import reconsider as check_cover

                        result = check_cover(actor, v, evidence, guard, pred, result)
                if self.formation is not None:
                    from junqi.search.rear import reconsider as check_rear

                    return check_rear(actor, v, evidence, pred, guard, result, raw_prior)
                if self.engineer:
                    from junqi.search.clearance import reconsider as check_engineer

                    return check_engineer(v, guard, evidence, pred, rows, self.posterior, result)
        return result

    def _finalize(self, actor, v, guard, pred, raw_prior, result, allow_rescue):
        """Only probe preferences and defence commitments vary after verification."""
        if self.probe:
            from junqi.search.probe import reconsider as test_probe

            result = test_probe(
                self.probe, v, guard, pred, raw_prior, result,
                balanced=self.balanced_probe,
            )
        if self.rescue and allow_rescue:
            from junqi.search.rescue import defend

            def baseline(old):
                return self.baseline_move(actor, old)

            result = defend(
                v, guard, result, raw_prior, baseline if self.committed else None,
                extend=self.extend,
            )
        return result

    def _search(
        self, actor, v, prior, evidence, pred, joint, guard, by_cell, risks, *, tag=b""
    ):
        weights = dict(zip(v.actions, prior, strict=True))
        if self.coverage:
            choices = [a for a in v.actions if weights[a]]
        else:
            peak = max(prior)
            choices = sorted(
                (a for a in v.actions if weights[a] >= 0.08 * peak),
                key=lambda a: (-round(weights[a], 6), a),
            )[:3]
        if len(choices) < 2:
            return prior
        sampler = Sampler(evidence, pred)
        rng = Random(crc32(str((v.board, v.history)).encode() + tag))
        guesses = [sampler.draw(rng, joint) for _ in range(4)]
        if self.coverage:
            from junqi.search.coverage import screen

            defend = self.raid and self.guarded and not guard.forced and not guard.danger
            extra = None
            if defend and self.stratify:
                from junqi.search.strata import strata

                extra = strata(v, evidence, guard.known, by_cell, sampler)
            ranked = screen(
                self.value, v, evidence, guesses, weights, defend=defend, strata=extra,
            )
            if self.guarded and (self.returns is not None or self.exchange_odds):
                from junqi.search.returns import adjust

                adjust(ranked, self.returns, self.exchange_odds, v, by_cell, guard, risks)
            if self.material is not None:
                from junqi.search.exchange import adjust as weigh_exchanges

                weigh_exchanges(
                    ranked, self.material, self.strength, v, evidence, pred, guard, self.counter,
                    self.mobility,
                )
            choices = self.shortlist(v, ranked)
            weights = {a: ranked[a] if a in choices else 0.0 for a in v.actions}
        own = opening(v)
        root, tree = Node(v.actions, prior), {}
        # Use identical worlds across alternatives to reduce comparison noise.
        # Back up each batch before selecting the next batch of continuations.
        for start in (0, 2):
            sims = []
            for guess in guesses[start : start + 2]:
                initial = own.copy()
                for i, rank in guess.items():
                    initial[i] = -rank
                for move in choices:
                    sim = Simulation(initial, v.history)
                    sim.move(move)
                    root.visits[move] += 1
                    sim.path.append((root, move))
                    sims.append(sim)
            early = None
            if self.afterstate is not None:
                from junqi.models.afterstate import evaluate as after_move

                early = after_move(self, sims)
            for _ in range(3):
                evaluate(actor, sims, tree)
            self.backup(sims, early)
        q = {a: root.total[a] / root.visits[a] for a in choices}
        if self.root_adjustment is not None:
            q = self.root_adjustment(actor, v, prior, weights, q)
        baseline = sum(q.values()) / len(q)
        for a in choices:
            weights[a] *= exp(7 * (q[a] - baseline))
        total = sum(weights.values())
        return [weights[a] / total for a in v.actions]
