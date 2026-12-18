from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace

import numpy as np
import pandas as pd
from transitleastsquares.transit_model import light_curve

from .clean import Rejected, mad
from .data import DATA, load
from .dataset import match_period
from .features import EARTHS_PER_SUN, binned, flatten_around, measure
from .search import MIN_SDE, MIN_SNR, Signal, phase_days, search

PROFILE_BINS = 400


def density(meta):
    radius = meta["radius"] if meta["radius"] > 0 else 1.0
    logg = meta["logg"] if np.isfinite(meta["logg"]) else 4.44
    return radius, 10 ** (logg - 4.438) / radius


def planet_model(time, period, t0, ratio, scaled, impact, dark=(0.35, 0.25)):
    tilt = np.degrees(np.arccos(min(impact / scaled, 1)))
    return light_curve(time, t0, period, ratio, scaled, tilt, 0.0, 90.0, list(dark), "quadratic")


def fake_planet(curve, rng):
    radius, rho = density(curve.meta)
    noise = mad(np.diff(curve.flux / np.median(curve.flux))) / np.sqrt(2)
    for _ in range(300):
        period = 10 ** rng.uniform(np.log10(0.6), np.log10(13))
        scaled = 4.2 * (period * np.sqrt(rho)) ** (2 / 3)
        ratio = 10 ** rng.uniform(0, np.log10(18)) / EARTHS_PER_SUN / radius
        impact = rng.uniform(0, 1)
        hours = 24 * period / np.pi / scaled * np.sqrt(max((1 + ratio) ** 2 - impact**2, 0))
        points = hours * 30 * 25 / period
        if scaled > 1.5 and ratio < 0.25 and 8 < ratio**2 / noise * np.sqrt(points) < 400:
            break
    else:
        return None, np.nan
    model = planet_model(curve.time, period, curve.time[0] + rng.uniform(0, period), ratio, scaled, impact)
    return replace(curve, flux=curve.flux * model), period


def eclipse_profile(donor, signal):
    time, _, flat, _ = flatten_around(donor, [signal])
    good = np.isfinite(flat)
    phase = phase_days(time[good], signal.period, signal.t0) / signal.period
    level, filled = binned(phase, flat[good], -0.5, 0.5, PROFILE_BINS)
    x = (np.arange(PROFILE_BINS) + 0.5) / PROFILE_BINS - 0.5
    out = np.abs(level - 1) < 3 * mad(level)
    return x, np.where(out, 1.0, np.minimum(level, 1.0)) if filled.mean() > 0.9 else None


def fake_eclipses(curve, donor, signal, blended, rng):
    x, profile = eclipse_profile(donor, signal)
    if profile is None or 1 - profile.min() < 0.02:
        return None, np.nan
    depth = 1 - profile.min()
    wanted = 10 ** rng.uniform(np.log10(3e-4), np.log10(0.03)) if blended else depth * rng.uniform(0.6, 1)
    share = min(wanted / depth, 0.5) if blended else wanted / depth
    period = signal.period * rng.uniform(0.9, 1.1)
    t0 = curve.time[0] + rng.uniform(0, period)
    lost = share * (1 - np.interp(phase_days(curve.time, period, t0) / period, x, profile, period=1))
    col, row = curve.col, curve.row
    if blended:
        angle, distance = rng.uniform(0, 2 * np.pi), 10 ** rng.uniform(np.log10(0.1), np.log10(2.0))
        col = col - lost * distance * np.cos(angle)
        row = row - lost * distance * np.sin(angle)
    return replace(curve, flux=curve.flux * (1 - lost), col=col, row=row), period


def one(job):
    host, label, seed, donor, donor_signal = job
    rng = np.random.default_rng(seed)
    try:
        curve = load(DATA / "raw" / host)
        if label == "planet":
            curve, period = fake_planet(curve, rng)
        else:
            curve, period = fake_eclipses(curve, load(DATA / "raw" / donor), donor_signal, label == "blend", rng)
        if curve is None:
            return None
        found, best = search(curve, threads=1)
        signals = found or ([best] if best else [])
        hit = next((k for k, s in enumerate(signals) if match_period(s.period, period) != "no"), None)
        truth = {"host": host, "label": label, "true_period": period, "recovered": hit is not None and bool(found)}
        if hit is None:
            return truth, None, None
        values, picture = measure(curve, signals, hit)
        s = signals[hit]
        row = {"file": f"{host}#{seed}", "number": hit, "match": "injected", "significant": s.sde >= MIN_SDE and s.snr >= MIN_SNR}
        row |= {k: v for k, v in asdict(s).items() if k not in ("flags", "sde", "transits")} | values
        return truth, row, picture
    except (Rejected, OSError):
        return None


def run(stars, examples, counts, folder=DATA, workers=14):
    quiet = stars[stars["split"].eq("train") & stars["kind"].eq("uncatalogued") & stars["state"].eq("none")]
    donors = examples[examples["split"].eq("train") & examples["kind"].isin(["detached", "semi_detached"]) & examples["depth"].gt(0.02)]
    rng = np.random.default_rng(7)
    jobs, groups = [], {}
    for label, count in counts.items():
        for _ in range(count):
            host = quiet.iloc[rng.integers(len(quiet))]
            donor = donors.iloc[rng.integers(len(donors))]
            signal = Signal(donor["period"], donor["t0"], donor["duration"], donor["depth"], donor["snr"], 0.0, 0, [])
            seed = len(jobs)
            jobs.append((host["file"], label, seed, donor["file"], signal))
            groups[f"{host['file']}#{seed}"] = {"label": label, "kind": "injected", "tic": host["tic"], "tmag": host["tmag"], "split": "train",
                                              "group": host["group"], "donor_group": -1 if label == "planet" else donor["group"]}
    with ProcessPoolExecutor(workers) as pool:
        done = []
        for count, result in enumerate(pool.map(one, jobs, chunksize=4), 1):
            done += [result] if result else []
            if count % 200 == 0:
                print(f"{count}/{len(jobs)} tried, {len(done)} injected", flush=True)
    pd.DataFrame([r[0] for r in done]).to_csv(folder / "injected_truth.csv", index=False)
    kept = [r for r in done if r[1]]
    rows = pd.DataFrame([r[1] | groups[r[1]["file"]] for r in kept])
    rows.to_csv(folder / "injected.csv", index=False)
    np.savez_compressed(folder / "injected_views.npz", level=np.array([r[2][0] for r in kept]), filled=np.array([r[2][1] for r in kept]))
    return rows
