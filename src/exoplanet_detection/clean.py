import numpy as np
from wotan import flatten

GAP = 0.5


class Rejected(Exception):
    pass


def mad(x):
    return 1.4826 * np.median(np.abs(x - np.median(x)))


def normalise(curve, min_points=2000, min_days=5):
    time, flux, err = curve.time, curve.flux, curve.err
    if len(time) < min_points:
        raise Rejected(f"only {len(time)} good points")
    if np.ptp(time) < min_days:
        raise Rejected(f"only {np.ptp(time):.1f} days of data")
    level = np.median(flux)
    if level <= 0:
        raise Rejected("median flux is not positive")
    flux, err = flux / level, err / level
    if mad(flux) == 0:
        raise Rejected("flux is constant")
    return time, flux, err


def transit_mask(time, period, t0, duration, width=1.5):
    phase = (time - t0 + period / 2) % period - period / 2
    return np.abs(phase) < width * duration / 2


def bridge(time, flux, mask):
    filled = flux.copy()
    edges = np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0]))
    for start, stop in zip(edges[::2], edges[1::2]):
        first, last = time[start], time[stop - 1]
        reach = max(last - first, 0.1)
        left = (time >= first - reach) & (time < first) & ~mask
        right = (time > last) & (time <= last + reach) & ~mask
        both = left.sum() > 20 and right.sum() > 20
        near = left | right
        if near.sum() < 5:
            continue
        centre = (first + last) / 2
        fit = np.polyfit(time[near] - centre, flux[near], 3 if both else 0)
        filled[start:stop] = np.polyval(fit, time[start:stop] - centre)
    return filled


def mirror(time, flux, edge, reach):
    near = np.abs(time - edge) <= reach / 2
    level = np.polyval(np.polyfit(time[near] - edge, flux[near], 1), 0)
    side = np.abs(time - edge) <= reach
    return 2 * edge - time[side][::-1], 2 * level - flux[side][::-1]


def segment_trend(time, flux, window):
    reach = window / 2
    if np.ptp(time) < window or len(time) < 100:
        return np.full(len(time), np.nan)
    before_t, before_f = mirror(time, flux, time[0], reach)
    after_t, after_f = mirror(time, flux, time[-1], reach)
    inside = slice(len(before_t) - 1, len(before_t) - 1 + len(time))
    padded_t = np.r_[before_t[:-1], time, after_t[1:]]
    padded_f = np.r_[before_f[:-1], flux, after_f[1:]]
    _, trend = flatten(padded_t, padded_f, method="biweight", window_length=window, return_trend=True)
    return trend[inside]


def detrend(time, flux, window=1.0, mask=None):
    filled = flux if mask is None or not mask.any() else bridge(time, flux, mask)
    cuts = np.flatnonzero(np.diff(time) > GAP) + 1
    pieces = zip(np.split(time, cuts), np.split(filled, cuts))
    trend = np.concatenate([segment_trend(t, f, window) for t, f in pieces])
    if np.isfinite(trend).sum() < 1000:
        raise Rejected("too few points left to detrend")
    return flux / trend, trend


def clip_up(flat, sigma=5):
    good = flat[np.isfinite(flat)]
    return flat < np.median(good) + sigma * mad(good)


def bin_time(time, flux, minutes=10):
    index = np.floor((time - time[0]) * 1440 / minutes).astype(int)
    _, index, count = np.unique(index, return_inverse=True, return_counts=True)
    return np.bincount(index, time) / count, np.bincount(index, flux) / count
