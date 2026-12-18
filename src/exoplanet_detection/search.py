from dataclasses import asdict, dataclass, replace

import numpy as np
from transitleastsquares import transitleastsquares

from .clean import bin_time, clip_up, detrend, mad, normalise, transit_mask

MIN_SDE = 7.0
MIN_SNR = 7.0
MIN_FIRST_SNR = 5.0
MAX_GLITCHES = 4
ONCE = 1e6


@dataclass
class Signal:
    period: float
    t0: float
    duration: float
    depth: float
    snr: float
    sde: float
    transits: int
    flags: list

    def as_dict(self):
        return asdict(self)


def phase_days(time, period, t0):
    return (time - t0 + period / 2) % period - period / 2


def noise_per_dip(flat, time, duration):
    step = np.median(np.diff(time))
    size = max(int(round(duration / step)), 1)
    n = len(flat) // size
    if n < 10:
        return mad(flat) / np.sqrt(size)
    return mad(flat[: n * size].reshape(n, size).mean(axis=1))


def dip(time, flat, period, t0, duration, noise):
    phase = phase_days(time, period, t0)
    inside = np.abs(phase) < 0.4 * duration
    near = (np.abs(phase) > 0.75 * duration) & (np.abs(phase) < 2.5 * duration)
    if inside.sum() < 3 or near.sum() < 3:
        return np.nan, np.nan
    epochs = len(np.unique(np.round((time[inside] - t0) / period)))
    return np.median(flat[near]) - np.median(flat[inside]), noise / np.sqrt(epochs)


def count_transits(time, period, t0, duration):
    phase = phase_days(time, period, t0)
    inside = np.abs(phase) < duration / 2
    epochs, points = np.unique(np.round((time[inside] - t0) / period), return_counts=True)
    expected = duration / np.median(np.diff(time))
    return int((points > 0.5 * expected).sum())


def dip_times(time, flat, period, t0, duration, share=0.25):
    phase = phase_days(time, period, t0)
    epoch = np.round((time - t0) / period)
    near = np.abs(phase) < 2.5 * duration
    needed = 0.25 * duration / np.median(np.diff(time))
    depths = {}
    for k in np.unique(epoch[near]):
        at = near & (epoch == k)
        inside, beside = np.abs(phase[at]) < 0.4 * duration, np.abs(phase[at]) > 0.75 * duration
        if inside.sum() >= needed and beside.sum() >= needed:
            depths[t0 + k * period] = np.median(flat[at][beside]) - np.median(flat[at][inside])
    deepest = max(depths.values(), default=0)
    return sorted((t for t, d in depths.items() if d > share * deepest > 0), key=lambda t: -depths[t])


def fix_alias(time, flat, period, t0, duration, noise):
    first, e1 = dip(time, flat, 2 * period, t0, duration, noise)
    second, e2 = dip(time, flat, 2 * period, t0 + period, duration, noise)
    gap = abs(first - second)
    if gap > 5 * np.hypot(e1, e2) and gap > 0.1 * max(first, second):
        return 2 * period, t0 if first > second else t0 + period, "period_doubled"
    main, e1 = dip(time, flat, period, t0, duration, noise)
    half, e2 = dip(time, flat, period, t0 + period / 2, duration, noise)
    if half > 5 * e2 and abs(main - half) < 3 * np.hypot(e1, e2) and half > 0.9 * main:
        return period / 2, t0, "period_halved"
    return period, t0, None


def related(period, other, tolerance=0.005):
    ratios = [1, 2, 3, 1 / 2, 1 / 3, 3 / 2, 2 / 3]
    return any(abs(period / (other * r) - 1) < tolerance for r in ratios)


def run_tls(time, flat, threads, min_period=0.4, max_period=13.0):
    top = min(max_period, np.ptp(time) / 2)
    model = transitleastsquares(time, flat, verbose=False)
    return model.power(period_min=min_period, period_max=top, use_threads=threads,
                       show_progress_bar=False, verbose=False)


def find_one(time, flux, known, threads, window):
    blocked = np.zeros(len(time), bool)
    for s in known:
        blocked |= transit_mask(time, s.period, s.t0, s.duration, 2)
    flat, _ = detrend(time, flux, window, blocked)
    untouched = flat
    for final in (False, True):
        keep = clip_up(flat) & ~blocked
        result = run_tls(*bin_time(time[keep], flat[keep]), threads)
        if not np.isfinite(result.period) or not np.isfinite(result.duration) or not result.duration > 0:
            return None
        if final or result.SDE < 5:
            break
        dips = transit_mask(time, result.period, result.T0, result.duration)
        flat, _ = detrend(time, flux, max(window, 3 * result.duration), blocked | dips)
    time, flat, untouched = time[keep], flat[keep], untouched[keep]
    period, t0, duration = float(result.period), float(result.T0), float(result.duration)
    quiet = ~transit_mask(time, period, t0, duration, 2)
    noise = noise_per_dip(flat[quiet], time[quiet], duration)
    period, t0, alias = fix_alias(time, flat, period, t0, duration, noise)
    depth, error = dip(time, flat, period, t0, duration, noise)
    unmasked, _ = dip(time, untouched, period, t0, duration, noise)
    if not unmasked / error >= MIN_FIRST_SNR:
        return None
    transits = count_transits(time, period, t0, duration)
    flags = [alias] if alias else []
    if transits < 3:
        flags.append("few_transits")
    times = dip_times(time, flat, period, t0, duration)
    if len(times) < 2:
        flags.append("single_dip")
        t0 = times[0] if times else t0
    return Signal(period, t0, duration, float(depth), float(depth / error), float(result.SDE), transits, flags)


def search(curve, limit=3, threads=4, window=1.0):
    time, flux, _ = normalise(curve)
    found, glitches, best = [], [], None
    while len(found) < limit and len(glitches) <= MAX_GLITCHES:
        signal = find_one(time, flux, found + glitches, threads, window)
        if signal is None:
            break
        if "single_dip" in signal.flags:
            glitches.append(replace(signal, period=ONCE))
            continue
        best = best or signal
        if signal.sde < MIN_SDE or not signal.snr >= MIN_SNR:
            break
        if any(related(signal.period, s.period) for s in found):
            signal.flags.append("related_to_earlier")
        found.append(signal)
    return found, best
