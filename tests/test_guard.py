from pathlib import Path
from random import Random

import pytest
import torch

from junqi._engine import Game
from junqi.agents.inference import probabilities
from junqi.audit_tactics import inspect_deep
from junqi.envs.game import Memory, deal, private_setup, reconstruct, replay, rotate
from junqi.models.policy import load_actor
from junqi.search.evidence import Evidence, ORIGINS
from junqi.search.guard import Guard, invasion
from junqi.search.sampling import match, supported
from junqi.training.storage import records
from junqi.web.service import BUNDLED


def test_supported_matches_forcing_one_rank_at_a_time():
    rng = Random(728)
    for first in (0, 1):
        b = deal(rng, "dev", "screen", "random")
        g = Game(b, first)
        mem = [Memory(private_setup(b, p), p, first) for p in (0, 1)]
        for step in range(160):
            if g.is_terminal():
                break
            if step % 17 == 0:
                p = g.current_player()
                evidence = Evidence(mem[p].history)
                known = supported(evidence)
                for j, token in evidence.at.items():
                    assert abs(b[59 - token if p else token]) in known[j]
                    for rank in evidence.options[token]:
                        prefs = evidence.options | {token: {rank}}
                        try:
                            match(prefs, ORIGINS)
                        except ValueError:
                            assert rank not in known[j]
                        else:
                            assert rank in known[j]
            event = g.step(rng.choice(g.get_legal_actions()))
            for m in mem:
                m.push(event)


def test_saturated_pair_suppresses_other_commanders():
    evidence = Evidence([])
    evidence.options[25] = evidence.options[26] = {8, 9}
    known = supported(evidence)
    assert known[25] == known[26] == {8, 9}
    assert 8 not in known[27] and 9 not in known[27]


@pytest.mark.parametrize("name", ["TACTIC-006", "TACTIC-007", "TACTIC-008", "TACTIC-009", "TACTIC-010", "TACTIC-012"])
def test_five_old_mistakes_and_private_replay(name):
    torch.set_num_threads(1)
    old, new = load_actor(BUNDLED["TACTIC-005"]), load_actor(BUNDLED[name])
    cases = Path(__file__).resolve().parents[1] / "examples/TACTIC-005-cases/replay.jsonl"
    labels = [
        "losing_attack",
        "losing_attack",
        "missed_forced_flag_next",
        "bomb_on_small_piece",
        "quiet_hanging_piece",
    ]
    for rec, label in zip(records(cases), labels, strict=True):
        replay(rec)
        p = rec["players"].index("a")
        k = rec["step"] - 1
        v = reconstruct(private_setup(rec["initial"], p), p, rec["first"], rec["events"][:k])
        chosen = rotate(rec["events"][k][1:3], p)
        probs = probabilities(old, v)
        assert probs[v.actions.index(chosen)] == pytest.approx(max(probs))
        assert inspect_deep(v, chosen)[label] == 1
        after = probabilities(new, v)
        assert after[v.actions.index(chosen)] == 0.0
        improved = v.actions[after.index(max(after))]
        assert not inspect_deep(v, improved)[label]
        if rec["game"] == 2:
            assert Guard(v, Evidence(v.history)).known[6] == {11}
        if rec["game"] == 3:
            assert improved == (7, 2)
            # Test every legal reply on the original board.
            g = replay(rec, k)
            g.step(improved)
            for reply in g.get_legal_actions():
                h = replay(rec, k)
                h.step(improved)
                h.step(reply)
                assert not h.is_terminal()
                assert (2, 1) in h.get_legal_actions() or (2, 3) in h.get_legal_actions()
                h.step((2, rec["initial"].index(-12)))
                assert h.result() == (p, "flag")


def test_rail_invasion_guard_and_draw_deadline():
    b = [0] * 60
    b[56], b[51], b[25] = 12, 11, -1
    known = {25: {1}}

    def danger(quiet=0):
        return invasion(
            b, 56, known, {25: [1.0] + [0.0] * 11}, {i for i, r in enumerate(b) if r}, quiet
        )

    assert danger() == 1
    b[46] = 3
    assert not danger()
    b[46] = b[51] = 0
    assert danger() == 1
    assert not danger(68)
