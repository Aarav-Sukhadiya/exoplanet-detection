import numpy as np
import pytest

from exoplanet_detection.data import Curve
from exoplanet_detection.examples import signals_to_use
from exoplanet_detection.features import GLOBAL_BINS, LOCAL_BINS, binned, measure
from exoplanet_detection.search import Signal

META = {"tmag": 10.0, "teff": 5800.0, "radius": 1.0, "logg": 4.44, "crowdsap": 0.99}


def make(period=3.0, depth=0.01, duration=0.12, ingress=0.1, secondary=0.0, odd=1.0, drift=0.0, phase=0.5, **meta):
    rng = np.random.default_rng(1)
    time = np.arange(0, 27, 2 / 1440)
    time = time[(time < 13) | (time > 14)]
    t0 = 1.0

    def event(centre, size):
        x = np.abs((time - centre + period / 2) % period - period / 2)
        return size * np.clip((duration / 2 - x) / (duration / 2 * ingress), 0, 1)

    primary = event(t0, depth) * np.where(np.round((time - t0) / period) % 2 == 1, odd, 1)
    dips = primary + event(t0 + phase * period, secondary)
    flux = 1 - dips + rng.normal(0, 0.0005, len(time))
    col = 100 + drift * primary + rng.normal(0, 0.0005, len(time))
    row = 50 + rng.normal(0, 0.0005, len(time))
    curve = Curve(1, 1, time, 1000 * flux, np.full(len(time), 0.5), col, row, META | meta)
    return curve, Signal(period, t0, duration, depth, 100.0, 20.0, 8, [])


def features(**kwargs):
    curve, signal = make(**kwargs)
    return measure(curve, [signal], 0)[0]


def test_clean_planet():
    got = features()
    assert got["odd_even_sigma"] < 4
    assert got["secondary_ratio"] < 0.05
    assert got["ingress"] < 0.3
    assert got["planet_radius"] == pytest.approx(10.9, abs=0.2)
    assert got["centroid_sigma"] < 5


def test_binary_signs():
    assert features(odd=0.7)["odd_even_ratio"] > 0.2
    assert features(ingress=1.0)["ingress"] > 0.7
    got = features(secondary=0.004, phase=0.3)
    assert got["secondary_phase"] == pytest.approx(0.3, abs=0.02)
    assert got["secondary_ratio"] == pytest.approx(0.4, abs=0.08)


def test_blend_moves_the_centroid():
    got = features(drift=1.0)
    assert got["centroid_sigma"] > 10
    assert got["centroid_offset"] == pytest.approx(1.0, abs=0.15)


def test_unmeasurable_values_are_missing_not_zero():
    got = features(tmag=5.0, radius=np.nan)
    assert "centroid_sigma" not in got
    assert np.isnan(got["planet_radius"]) and np.isnan(got["duration_ratio"])


def test_views_have_fixed_size_and_mark_empty_bins():
    curve, signal = make()
    level, filled = measure(curve, [signal], 0)[1]
    assert len(level) == len(filled) == GLOBAL_BINS + 4 * LOCAL_BINS
    assert np.isfinite(level).all()
    level, filled = binned(np.array([0.1, 0.9]), np.array([1.0, 3.0]), 0, 1, 3)
    assert filled.tolist() == [True, False, True] and level.tolist() == [1, 2, 3]


def test_only_signals_at_the_catalogue_period_get_its_label():
    _, a = make(period=3.0)
    _, b = make(period=5.1)
    assert signals_to_use([a, b], a, "planet", [3.0]) == [(0, "exact")]
    assert signals_to_use([b], b, "eb", [3.0]) == []
    assert signals_to_use([], a, "planet", [3.0]) == [(0, "exact")]
    assert signals_to_use([a, b], a, "other", []) == [(0, "n/a"), (1, "n/a")]
