import numpy as np
from astropy.timeseries import LombScargle
from scipy.ndimage import median_filter
from scipy.optimize import least_squares

from .clean import GAP, bin_time, clip_up, detrend, mad, normalise, transit_mask
from .search import dip, noise_per_dip, phase_days

GLOBAL_BINS = 201
LOCAL_BINS = 61
LOCAL_WIDTH = 2.5
SATURATED = 6.8
DAYS_PER_YEAR = 365.25
SUN_TRANSIT_DAYS = 13.0 / 24
EARTHS_PER_SUN = 109.08


def flatten_around(curve, signals):
    time, flux, _ = normalise(curve)
    mask = np.zeros(len(time), bool)
    for s in signals:
        mask |= transit_mask(time, s.period, s.t0, s.duration)
    window = max([1.0] + [3 * s.duration for s in signals])
    flat, _ = detrend(time, flux, window, mask)
    return time, flux, flat, mask


def contrast(phase, values, duration):
    inside = np.abs(phase) < 0.4 * duration
    near = (np.abs(phase) > 0.75 * duration) & (np.abs(phase) < 2 * duration)
    if inside.sum() < 5 or near.sum() < 5:
        return np.nan
    return np.median(values[near]) - np.median(values[inside])


def scan(time, values, period, t0, duration):
    away = 1.5 * duration / period
    if away >= 0.45:
        return np.array([]), np.array([])
    shifts = np.arange(away, 1 - away, max(duration / period / 3, 0.002))
    depths = np.array([contrast(phase_days(time, period, t0 + x * period), values, duration) for x in shifts])
    good = np.isfinite(depths)
    return shifts[good], depths[good]


def odd_even(time, flat, s, noise):
    odd, e1 = dip(time, flat, 2 * s.period, s.t0, s.duration, noise)
    even, e2 = dip(time, flat, 2 * s.period, s.t0 + s.period, s.duration, noise)
    gap = abs(odd - even)
    return {"odd_even_sigma": gap / np.hypot(e1, e2), "odd_even_ratio": gap / s.depth}


def secondary(time, flat, s, noise):
    shifts, depths = scan(time, flat, s.period, s.t0, s.duration)
    if len(depths) < 5:
        return {"secondary_phase": np.nan}
    at = int(np.argmax(depths))
    half, error = dip(time, flat, s.period, s.t0 + s.period / 2, s.duration, noise)
    return {"secondary_sigma": depths[at] / error, "secondary_ratio": depths[at] / s.depth,
            "secondary_phase": shifts[at], "half_sigma": half / error, "half_ratio": half / s.depth,
            "bump_ratio": -depths.min() / s.depth, "red_noise_snr": s.depth / max(mad(depths), 1e-7)}


def trapezoid(x, depth, width, slope):
    edge = np.abs(x) - width / 2 * (1 - slope)
    return 1 - depth * np.clip(1 - edge / (width / 2 * slope), 0, 1)


def shape(time, flat, s):
    phase = phase_days(time, s.period, s.t0) / s.duration
    level, filled = binned(phase, flat, -LOCAL_WIDTH, LOCAL_WIDTH, LOCAL_BINS)
    x = np.linspace(-LOCAL_WIDTH, LOCAL_WIDTH, 2 * LOCAL_BINS + 1)[1::2]
    near = filled & (np.abs(x) < 1.5) & (np.abs(x) * s.duration < s.period / 2)
    if near.sum() < 12 or not s.depth > 0:
        return {}
    y = (level[near] - 1) / s.depth + 1

    def miss(p):
        return trapezoid(x[near], p[0], p[1], p[2]) + p[3] - y

    tries = [least_squares(miss, [1, 1, slope, 0], bounds=([0, 0.2, 0.02, -1], [5, 2.9, 1, 1]), loss="soft_l1", f_scale=0.1)
             for slope in (0.15, 0.5, 0.9)]
    best = min(tries, key=lambda r: r.cost)
    return {"ingress": best.x[2], "fit_width": best.x[1], "fit_scatter": np.std(miss(best.x))}


def duration_check(s, meta):
    radius, logg = meta["radius"], meta["logg"]
    out = {"duty": s.duration / s.period, "planet_radius": EARTHS_PER_SUN * radius * np.sqrt(max(s.depth, 0))}
    density = 10 ** (logg - 4.438) / radius if radius > 0 else np.nan
    out["duration_ratio"] = s.duration / (SUN_TRANSIT_DAYS * (s.period / DAYS_PER_YEAR / density) ** (1 / 3))
    return out


def rotation(time, flux, mask, s):
    keep = ~mask
    t, f = bin_time(time[keep], flux[keep], 10)
    if len(t) < 300:
        return {}
    grid = np.linspace(1 / 13, 8, 12000)
    power = LombScargle(t, f).power(grid)
    top = int(np.argmax(power))
    steps = np.log2(s.period * grid[top])
    return {"rotation_power": power[top], "rotation_offset": abs(steps - np.round(steps)), "rotation_ratio": steps,
            "variability": np.ptp(np.percentile(f, [5, 95])) / 2, "variability_to_depth": np.ptp(np.percentile(f, [5, 95])) / 2 / s.depth}


def waves(time, flux, mask, s):
    angle = 2 * np.pi * (time[~mask] - s.t0) / s.period
    if len(angle) < 1000:
        return {}
    t = (time[~mask] - time.mean()) / np.ptp(time)
    columns = [np.ones_like(t), t, t**2, np.cos(angle), np.sin(angle), np.cos(2 * angle), np.sin(2 * angle)]
    fit = np.linalg.lstsq(np.stack(columns, 1), flux[~mask], rcond=None)[0]
    return {"wave_once": np.hypot(fit[3], fit[4]) / s.depth, "wave_twice": np.hypot(fit[5], fit[6]) / s.depth}


def slow_part(time, values):
    t, v = bin_time(time, values, 10)
    return np.interp(time, t, median_filter(v, 145, mode="nearest"))


def centroid(curve, s):
    if not curve.meta["tmag"] > SATURATED:
        return {}
    good = np.isfinite(curve.col) & np.isfinite(curve.row)
    if good.sum() < 2000:
        return {}
    time, moves, scale = curve.time[good], [], []
    phase = phase_days(time, s.period, s.t0)
    for axis in (curve.col[good], curve.row[good]):
        steady = axis - slow_part(time, axis)
        _, others = scan(time, steady, s.period, s.t0, s.duration)
        moves.append(contrast(phase, steady, s.duration))
        scale.append(mad(others) if len(others) >= 8 else np.nan)
    shift, scale = np.hypot(*moves), np.hypot(*scale)
    return {"centroid_sigma": shift / max(scale, 1e-7), "centroid_offset": shift / s.depth, "centroid_error": scale / s.depth}


def transit_spread(time, flat, s, noise):
    number = np.round((time - s.t0) / s.period).astype(int)
    phase = phase_days(time, s.period, s.t0)
    cuts = np.flatnonzero(np.diff(time) > GAP)
    edges = np.r_[time[0], time[cuts], time[cuts + 1], time[-1]]
    depths, beside = [], []
    for k in np.unique(number):
        at = number == k
        if (at & (np.abs(phase) < s.duration / 2)).sum() < 5:
            continue
        depth = contrast(phase[at], flat[at], s.duration)
        if np.isfinite(depth):
            depths.append(depth)
            beside.append(np.abs(edges - s.t0 - k * s.period).min() < s.duration)
    if len(depths) < 2:
        return {"beside_gap": np.mean(beside) if beside else np.nan}
    depths = np.array(depths)
    return {"depth_spread": np.std(depths) / np.hypot(noise, 1e-6), "depth_spread_ratio": np.std(depths) / s.depth,
            "deepest_share": depths.max() / max(depths.sum(), 1e-9) * len(depths), "beside_gap": np.mean(beside)}


def measure(curve, signals, number):
    s = signals[number]
    time, flux, flat, mask = flatten_around(curve, signals)
    others = np.zeros(len(time), bool)
    for k, other in enumerate(signals):
        if k != number and abs(other.period / s.period - 1) > 0.005:
            others |= transit_mask(time, other.period, other.t0, other.duration)
    keep = clip_up(flat) & ~others
    quiet = keep & ~mask
    t, f = time[keep], flat[keep]
    noise = noise_per_dip(flat[quiet], time[quiet], s.duration) if quiet.sum() > 500 else noise_per_dip(f, t, s.duration)
    out = {"log_period": np.log10(s.period), "log_depth": np.log10(max(s.depth, 1e-6)), "log_snr": np.log10(max(s.snr, 1e-3)),
           "sde": s.sde, "transits": s.transits, "doubled": float("period_doubled" in s.flags),
           "halved": float("period_halved" in s.flags), "crowdsap": curve.meta["crowdsap"], "signals": len(signals)}
    out |= odd_even(t, f, s, noise) | secondary(t, f, s, noise) | shape(t, f, s) | duration_check(s, curve.meta)
    out |= rotation(time, flux, mask, s) | waves(time, flux, mask, s) | centroid(curve, s) | transit_spread(t, f, s, noise)
    return out, views(t, f, s, out["secondary_phase"])


def binned(x, values, low, high, bins):
    index = np.floor((x - low) / (high - low) * bins).astype(int)
    inside = (index >= 0) & (index < bins)
    index, values = index[inside], values[inside]
    order = np.argsort(index, kind="stable")
    index, values = index[order], values[order]
    level, filled = np.full(bins, np.nan), np.zeros(bins, bool)
    names, starts = np.unique(index, return_index=True)
    for name, part in zip(names, np.split(values, starts[1:])):
        level[name], filled[name] = np.median(part), True
    if filled.any():
        level[~filled] = np.interp(np.flatnonzero(~filled), np.flatnonzero(filled), level[filled])
    return level, filled


def views(time, flat, s, secondary_phase):
    def local(where, t0):
        phase = phase_days(time[where], s.period, t0)
        return binned(phase / s.duration, flat[where], -LOCAL_WIDTH, LOCAL_WIDTH, LOCAL_BINS)

    every = np.ones(len(time), bool)
    odd = np.round((time - s.t0) / s.period).astype(int) % 2 == 1
    shift = 0.5 if not np.isfinite(secondary_phase) else secondary_phase
    parts = [binned(phase_days(time, s.period, s.t0) / s.period, flat, -0.5, 0.5, GLOBAL_BINS),
             local(every, s.t0), local(every, s.t0 + shift * s.period), local(odd, s.t0), local(~odd, s.t0)]
    level = np.concatenate([p[0] for p in parts]) - 1
    filled = np.concatenate([p[1] for p in parts])
    return np.where(np.isfinite(level), level, 0).astype(np.float32), filled
