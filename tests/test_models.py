import numpy as np
import pandas as pd
import pytest
import torch

from exoplanet_detection.baseline import NOT_FEATURES, feature_names, weights
from exoplanet_detection.cnn import Net, Scaler, pictures
from exoplanet_detection.evaluate import resample, scores
from exoplanet_detection.features import GLOBAL_BINS, LOCAL_BINS, measure
from exoplanet_detection.inject import fake_eclipses, fake_planet
from exoplanet_detection.search import search
from test_features import make


def test_fake_planet_is_found_at_its_period():
    host, _ = make(depth=0.0)
    curve, period = fake_planet(host, np.random.default_rng(5))
    assert curve.flux.min() < host.flux.min()
    found, _ = search(curve, threads=2)
    assert any(abs(s.period / period - 1) < 0.01 or abs(s.period / period - 2) < 0.02 or abs(s.period / period - 0.5) < 0.005 for s in found)


def test_no_fake_planet_around_a_giant_star():
    host, _ = make(depth=0.0, radius=60.0, logg=1.2)
    assert fake_planet(host, np.random.default_rng(0))[0] is None


def test_fake_blend_is_shallow_and_moves_the_centroid():
    host, _ = make(depth=0.0)
    donor, signal = make(depth=0.3, ingress=1.0, secondary=0.1)
    signal.depth = 0.3
    curve, period = fake_eclipses(host, donor, signal, True, np.random.default_rng(3))
    lost = 1 - curve.flux / host.flux
    assert 2e-4 < lost.max() < 0.04
    assert np.corrcoef(lost, np.hypot(curve.col - host.col, curve.row - host.row))[0, 1] > 0.99
    assert 0.9 * 3 <= period <= 1.1 * 3


def test_model_never_sees_names_labels_or_brightness():
    table = pd.DataFrame(columns=sorted(NOT_FEATURES) + ["log_period", "ingress"])
    assert feature_names(table) == ["log_period", "ingress"]
    assert {"tmag", "tic", "label", "kind", "split", "group", "file"} <= NOT_FEATURES


def test_each_star_and_class_weighs_the_same():
    table = pd.DataFrame({"file": ["a", "a", "b", "c"], "label": ["planet", "planet", "planet", "eb"]})
    got = weights(table)
    assert got[0] + got[1] == pytest.approx(got[2])
    assert got[:3].sum() == pytest.approx(got[3])


def test_network_shapes_and_missing_values():
    level = np.zeros((3, GLOBAL_BINS + 4 * LOCAL_BINS), np.float32)
    image = torch.as_tensor(pictures(level, level == 0, np.array([0.01, 0.0, 0.1])))
    values = np.array([[1.0, np.nan], [2.0, 3.0], [4.0, 5.0]])
    facts = Scaler(values)(values)
    assert facts.shape == (3, 4) and np.isfinite(facts).all() and facts[0, 3] == 1
    assert Net(4).eval()(image, torch.as_tensor(facts)).shape == (3, 4)


def test_scores_and_grouped_resampling():
    truth = np.array([0, 1, 2, 3])
    assert scores(truth, np.eye(4))["macro_f1"] == 1
    group = np.array([5, 5, 9])
    pick = resample(group, np.random.default_rng(0))
    assert (np.isin(pick, [0]).sum() == np.isin(pick, [1]).sum())
