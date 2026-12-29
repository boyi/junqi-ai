"""Attach final public tactical checks to exactly the 016 search baseline."""

import argparse
import json
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import torch

from junqi.training.storage import save


def build(
    source,
    output,
    *,
    rescue=False,
    committed=False,
    material=None,
    strength=3.0,
    counter=0.0,
    minefield=None,
    share=0.6,
    extend=False,
    probe=None,
    balanced_probe=False,
    mobility=None,
    scale=1.5,
    advantage=None,
    keep_capture=False,
    replies=None,
    posterior=None,
    outcome=None,
    contact=None,
    protect_contact=False,
    cover=None,
    stable=False,
    engineer=False,
    leaf=None,
    formation=None,
    army=None,
    conditional=False,
    confirm_rear=False,
    keep_mobile=False,
    contest=None,
    positive=False,
    camp_route=False,
    last_exit=None,
):
    data = source.read_bytes()
    if (
        sha256(data).hexdigest()
        != "82e9ac2611cff38a4aaae042169e75e8e556494bb929f845ea383bbe0255653f"
    ):
        raise ValueError("expected original TACTIC-016 weights")
    payload = torch.load(BytesIO(data), map_location="cpu", weights_only=True)
    if material is not None:
        from junqi.search.exchange import values

        if not 0 < strength <= 8:
            raise ValueError("expected a positive exchange strength up to 8")
        fitted = json.loads(material.read_text())["material"]
        payload["exchange037"] = values(fitted)[1:]
        payload["strength037"] = strength
    if counter:
        if not 0 < counter <= 1 or material is None or not committed:
            raise ValueError(
                "counter requires committed material and a fraction in (0, 1]"
            )
        payload["counter039"] = counter
    if type(stable) is not bool or (stable and contact is None):
        raise ValueError("stable sampling requires 048")
    if stable:
        payload["stable050"] = True
    if type(engineer) is not bool or (engineer and (cover is None or not stable)):
        raise ValueError("engineer recheck requires stable 049")
    if engineer:
        payload["engineer050"] = True
    if type(conditional) is not bool or (conditional and army is None):
        raise ValueError("conditional evaluation requires 053")
    if type(confirm_rear) is not bool or (confirm_rear and not conditional):
        raise ValueError("rear confirmation requires 054")
    if type(keep_mobile) is not bool or (keep_mobile and army is None):
        raise ValueError("mobility preservation requires 053")
    if last_exit is not None:
        if (
            last_exit not in ("exact", "cautious", "forced")
            or not keep_mobile
            or conditional
            or contest is not None
        ):
            raise ValueError("last-exit check requires the 054H control")
        payload["last_exit057"] = last_exit
    if type(positive) is not bool or (positive and contest is None):
        raise ValueError("positive threshold requires the 055 critic")
    if type(camp_route) is not bool or (camp_route and (contest is None or positive)):
        raise ValueError("camp route requires the 055 control")
    if camp_route:
        payload["camp_route055"] = True
    if positive:
        payload["positive055"] = True
    if contest is not None:
        from junqi.models.contest import Contest
        from junqi.models.formation import restore_into

        if not keep_mobile or conditional:
            raise ValueError("contest requires the 054H control")
        params = torch.load(contest, map_location="cpu", weights_only=True)
        payload["contest055"] = restore_into(Contest(), params).state_dict()
    if keep_mobile:
        payload["keep_mobile054"] = True
    if conditional:
        payload["conditional054"] = True
    if confirm_rear:
        payload["confirm_rear054"] = True
    if army is not None:
        from junqi.models.army import Army
        from junqi.models.formation import restore_into

        if formation is not None or leaf is None:
            raise ValueError("army needs 051 without a second formation model")
        params = torch.load(army, map_location="cpu", weights_only=True)
        payload["army053"] = restore_into(Army(), params).state_dict()
    if formation is not None:
        from junqi.models.formation import restore as restore_formation

        if leaf is None:
            raise ValueError("formation model requires the 051 leaf critic")
        params = torch.load(formation, map_location="cpu", weights_only=True)
        payload["formation052"] = restore_formation(params).state_dict()
    if leaf is not None:
        from junqi.models.leaf import restore as restore_leaf

        if cover is None or not stable or engineer:
            raise ValueError("leaf evaluation requires the 050 control")
        params = torch.load(leaf, map_location="cpu", weights_only=True)
        payload["leaf051"] = restore_leaf(params).state_dict()
    if cover is not None:
        from junqi.models.cover import restore as restore_cover

        if contact is None or protect_contact:
            raise ValueError("cover requires unprotected 048")
        params = torch.load(cover, map_location="cpu", weights_only=True)
        payload["cover049"] = restore_cover(params).state_dict()
    if protect_contact:
        if contact is None:
            raise ValueError("contact protection requires 048")
        payload["protect_contact048"] = True
    if contact is not None:
        from junqi.models.contact import restore as restore_contact

        if outcome is None or material is None:
            raise ValueError("contact requires 047 with exchange values")
        params = torch.load(contact, map_location="cpu", weights_only=True)
        payload["contact048"] = restore_contact(params).state_dict()
    if outcome is not None:
        from junqi.models.outcome import restore as restore_outcome

        if posterior is None:
            raise ValueError("outcome comparison requires the 046 posterior")
        params = torch.load(outcome, map_location="cpu", weights_only=True)
        payload["outcome047"] = restore_outcome(params).state_dict()
    if posterior is not None:
        from junqi.search.posterior import load

        if replies is None:
            raise ValueError("posterior requires distilled replies")
        payload["posterior046"] = load(
            json.loads(posterior.read_text())["weights"]
        ).tolist()
    if replies is not None:
        from junqi.models.continuation import restore

        if advantage is None:
            raise ValueError("distilled replies require paired advantage")
        if replies.suffix == ".json":
            raw = json.loads(replies.read_text())["weights"]
            weights = {k: torch.tensor(v, dtype=torch.float32) for k, v in raw.items()}
        else:
            weights = torch.load(replies, map_location="cpu", weights_only=True)[
                "weights"
            ]
        payload["replies045"] = restore(payload["actor"], weights).learned()
    if keep_capture:
        if advantage is None:
            raise ValueError("keeping a capture requires advantage")
        payload["keep_capture044"] = True
    if advantage is not None:
        from junqi.search.advantage import model

        if not extend or any(v is not None for v in (mobility, probe, minefield)):
            raise ValueError("advantage requires extended 039 alone")
        fitted = json.loads(advantage.read_text())
        payload["advantage044"], payload["margin044"] = model(
            fitted["weights"], fitted["margin"]
        )
    if mobility is not None:
        from junqi.search.mobility import load

        if not extend or minefield is not None or probe is not None:
            raise ValueError(
                "mobility requires extended 039 without a probe or minefield"
            )
        payload["mobility043"], payload["scale043"] = load(
            json.loads(mobility.read_text())["weights"], scale
        )
    if balanced_probe:
        if probe is None:
            raise ValueError("balanced probes require probe weights")
        payload["balanced041"] = True
    if probe is not None:
        from junqi.search.probe import weights as probe_weights

        if counter != 1 or minefield is not None:
            raise ValueError("probe requires the 039 rank predictions")
        payload["probe041"] = probe_weights(json.loads(probe.read_text())["weights"])
    if extend:
        if counter != 1:
            raise ValueError("extended defence requires 039")
        payload["extend040"] = True
    if minefield is not None:
        from junqi.search.minefield import weights

        if counter != 1 or not 0 < share < 1:
            raise ValueError("minefield needs 039 and a share between zero and one")
        payload["field040"] = weights(json.loads(minefield.read_text())["weights"])
        payload["share040"] = share
    if committed:
        payload["commit036"] = True
    if rescue or committed:
        payload["rescue036"] = True
    save(output, dict(payload, verify035=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--rescue", action="store_true", help="include 036 continuous defence"
    )
    parser.add_argument(
        "--committed",
        action="store_true",
        help="verify the underlying policy would choose the threatened move",
    )
    parser.add_argument("--material", type=Path, help="037 fitted material scores")
    parser.add_argument("--strength", type=float, default=3.0)
    parser.add_argument(
        "--counter", type=float, default=0.0, help="fraction of global response risk"
    )
    parser.add_argument(
        "--extend", action="store_true", help="recheck defensive substitutions"
    )
    parser.add_argument("--advantage", type=Path)
    parser.add_argument("--replies", type=Path)
    parser.add_argument("--posterior", type=Path)
    parser.add_argument("--outcome", type=Path)
    parser.add_argument("--contact", type=Path)
    parser.add_argument("--protect-contact", action="store_true")
    parser.add_argument("--cover", type=Path)
    parser.add_argument("--stable", action="store_true", help="round 048+ quota inputs")
    parser.add_argument("--keep-capture", action="store_true")
    parser.add_argument("--probe", type=Path)
    parser.add_argument("--mobility", type=Path)
    parser.add_argument("--scale", type=float, default=1.5)
    parser.add_argument("--balanced-probe", action="store_true")
    parser.add_argument("--minefield", type=Path)
    parser.add_argument("--share", type=float, default=0.6)
    parser.add_argument(
        "--engineer", action="store_true", help="recheck likely mine assaults"
    )
    parser.add_argument("--leaf", type=Path, help="051 simulated leaf critic")
    parser.add_argument("--formation", type=Path, help="052 joint rear formation model")
    parser.add_argument("--army", type=Path, help="053 joint full-army observations")
    parser.add_argument(
        "--conditional", action="store_true", help="054 stratified action values"
    )
    parser.add_argument(
        "--confirm-rear", action="store_true", help="require three independent batches"
    )
    parser.add_argument(
        "--keep-mobile", action="store_true", help="054H avoid non-flag HQ entries"
    )
    parser.add_argument("--last-exit", choices=("exact", "cautious", "forced"))
    parser.add_argument("--contest", type=Path, help="055 paired attack critic")
    parser.add_argument(
        "--positive", action="store_true", help="055P require gain above zero"
    )
    parser.add_argument(
        "--camp-route",
        action="store_true",
        help="055R open and follow an engineer route",
    )
    build(**vars(parser.parse_args()))
