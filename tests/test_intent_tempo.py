from junqi.search.intent import NAMES, Forecast
from scripts.intent_tempo import detour, would_retain


def test_same_officer_returns_or_spends_two_turns_to_reach_the_original_destination():
    reply = (1, 27, 32, 2, -1, -1)
    rows = ((reply, 0.25, (35, 5)), (reply, 0.125, (35, 10)), (reply, 0.5, (45, 5)))
    assert detour((10, 5), (10, 35), rows) == 0.375
    assert detour((45, 5), (10, 35), rows) == 0.125


def test_returning_to_capture_an_intruder_is_not_a_quiet_detour():
    reply = (1, 27, 10, 0, -1, -1)
    assert detour((10, 5), (10, 35), ((reply, 1.0, (35, 10)),)) == 0


def test_no_extra_veto_on_equal_or_missing_forecast_mass():
    reply = (1, 27, 32, 2, -1, -1)
    x = tuple(0.25 if name == "follow" else 0.0 for name in NAMES)
    for mass, retain in [(0.25, False), (0.5, True)]:
        pred = Forecast(x, ((reply, mass, (35, 5)),))
        assert would_retain((10, 5), (10, 35), pred) is retain
    assert not would_retain((10, 5), (10, 35), Forecast(x, ()))
