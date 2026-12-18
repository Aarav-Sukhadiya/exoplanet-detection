import numpy as np
import pytest

from exoplanet_detection.clean import Rejected, detrend, normalise
from exoplanet_detection.data import Curve, is_valid_fits, parse_name
from exoplanet_detection.search import search


def make(dips=(), noise=500e-6, days=27, seed=0, gap=True, spots=0.0):
    rng = np.random.default_rng(seed)
    time = np.arange(0, days, 2 / 1440)
    if gap:
        time = time[(time < 13) | (time > 14)]
    flux = 1 + spots * np.sin(2 * np.pi * time / 6) + rng.normal(0, noise, len(time))
    for period, t0, duration, depth in dips:
        phase = (time - t0 + period / 2) % period - period / 2
        flux[np.abs(phase) < duration / 2] -= depth
    zero = np.zeros(len(time))
    return Curve(1, 1, time, 1000 * flux, np.full(len(time), 1000 * noise), zero, zero)


def test_planet_period():
    found, _ = search(make([(3.3, 1.1, 0.12, 1500e-6)], spots=0.005))
    assert abs(found[0].period / 3.3 - 1) < 2e-3
    assert abs(found[0].depth / 1500e-6 - 1) < 0.15


def test_unequal_eclipses_double_the_period():
    found, _ = search(make([(4.0, 1.0, 0.15, 0.05), (4.0, 3.0, 0.15, 0.035)]))
    assert abs(found[0].period / 4.0 - 1) < 2e-3


def test_leftover_eclipses_are_flagged():
    found, _ = search(make([(4.0, 1.0, 0.15, 0.05), (4.0, 2.7, 0.15, 0.02)]))
    assert all("related_to_earlier" in s.flags for s in found[1:])


def test_two_planets():
    found, _ = search(make([(3.3, 1.1, 0.12, 2000e-6), (7.9, 2.3, 0.15, 1500e-6)]))
    periods = [s.period for s in found]
    assert any(abs(p / 3.3 - 1) < 3e-3 for p in periods)
    assert any(abs(p / 7.9 - 1) < 3e-3 for p in periods)


def glitch(curve, start=8.0, length=0.3, depth=0.01):
    curve.flux[(curve.time > start) & (curve.time < start + length)] *= 1 - depth
    return curve


def test_one_dip_is_not_a_period():
    assert search(glitch(make()))[0] == []


def test_one_dip_does_not_hide_a_planet():
    found, _ = search(glitch(make([(3.3, 1.1, 0.12, 1500e-6)])))
    assert len(found) == 1 and abs(found[0].period / 3.3 - 1) < 2e-3


def test_two_transits_are_enough():
    found, _ = search(make([(11.5, 3.0, 0.2, 3000e-6)]))
    assert abs(found[0].period / 11.5 - 1) < 3e-3


def test_trend_is_unbiased_at_gaps():
    curve = make(noise=50e-6, spots=0.01)
    time, flux, _ = normalise(curve)
    flat, _ = detrend(time, flux)
    edge = (np.abs(time - 13) < 0.2) | (np.abs(time - 14) < 0.2) | (time < 0.2)
    assert abs(np.median(flat[edge]) - 1) < 100e-6


@pytest.mark.parametrize("seed", range(3))
def test_noise_gives_nothing(seed):
    assert search(make(seed=seed, spots=0.003))[0] == []


def test_bad_curves_are_rejected():
    short = make(days=2)
    with pytest.raises(Rejected):
        normalise(short)
    flat = make()
    flat.flux[:] = 5
    with pytest.raises(Rejected):
        normalise(flat)


def test_broken_file(tmp_path):
    path = tmp_path / "x.fits"
    path.write_bytes(b"SIMPLE  =")
    assert not is_valid_fits(path)


def test_file_name():
    assert parse_name("tess2019058134432-s0009-0000000036734222-0139-s_lc.fits") == (36734222, 9)
    with pytest.raises(ValueError):
        parse_name("../../etc/passwd")
