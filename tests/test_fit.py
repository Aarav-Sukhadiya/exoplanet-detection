import numpy as np
import pytest

from exoplanet_detection.data import Curve
from exoplanet_detection.fit import axis_ratio, fit
from exoplanet_detection.inject import planet_model
from exoplanet_detection.search import Signal
from exoplanet_detection.stellar import limb_darkening, star_facts
from test_features import META


def transit(ratio=0.1, impact=0.3, period=3.0, rho=1.0):
    rng = np.random.default_rng(2)
    time = np.arange(0, 27, 2 / 1440)
    time = time[(time < 13) | (time > 14)]
    dark = limb_darkening(5800, 4.44)
    flux = planet_model(time, period, 1.0, ratio, axis_ratio(period, rho), impact, dark) + rng.normal(0, 0.0008, len(time))
    zero = np.zeros(len(time))
    curve = Curve(1, 1, time, 1000 * flux, zero + 0.8, zero, zero, META)
    return curve, Signal(period, 1.0, 0.12, ratio**2, 100.0, 20.0, 8, [])


def test_earth_and_sun():
    assert axis_ratio(365.25, 1.0) == pytest.approx(215, abs=0.5)


def test_quick_fit_finds_the_size():
    curve, signal = transit()
    got, _ = fit(curve, [signal], 0, star_facts(META), full=False)
    assert got["state"] == "quick" and got["chi2"] == pytest.approx(1, abs=0.2)
    assert got["values"]["radius_ratio"]["value"] == pytest.approx(0.1, rel=0.04)
    assert got["values"]["planet_radius"]["value"] == pytest.approx(10.9, rel=0.04)


def test_huge_and_grazing_signals_are_flagged():
    curve, signal = transit(ratio=0.25)
    assert "too_big_for_a_planet" in fit(curve, [signal], 0, star_facts(META), full=False)[0]["flags"]
    curve, signal = transit(ratio=0.15, impact=1.0)
    signal.depth = 0.005
    assert "grazing" in fit(curve, [signal], 0, star_facts(META), full=False)[0]["flags"]


def test_missing_star_values_are_assumed_and_flagged():
    star = star_facts(META | {"radius": np.nan, "logg": np.nan, "teff": np.nan})
    assert star["radius"] == 1 and star["notes"] == ["star_properties_assumed"] and star["log_rho_error"] == 1
    assert star_facts(META, {"rad": 0.5, "e_rad": 0.01, "rho": 3.0, "e_rho": 0.6, "Teff": 3500.0, "logg": 4.9})["radius_error"] == 0.015
