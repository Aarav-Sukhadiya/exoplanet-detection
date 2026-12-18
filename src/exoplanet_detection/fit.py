import emcee
import numpy as np
from scipy.optimize import least_squares
from transitleastsquares.transit_model import light_curve

from .clean import clip_up, mad, transit_mask
from .features import EARTHS_PER_SUN, flatten_around
from .stellar import limb_darkening

NAMES = ["t0", "period", "log_ratio", "impact", "log_rho", "u1", "u2", "level"]
SUNS_PER_AU = 215.03
TOO_BIG = 22.0
WALKERS = 32


def windows(curve, signals, number):
    s = signals[number]
    time, _, flat, _ = flatten_around(curve, signals)
    others = np.zeros(len(time), bool)
    for k, other in enumerate(signals):
        if k != number and abs(other.period / s.period - 1) > 0.005:
            others |= transit_mask(time, other.period, other.t0, other.duration)
    keep = clip_up(flat) & np.isfinite(flat) & ~others
    time, flat = time[keep], flat[keep]
    reach = min(3 * s.duration, 0.45 * s.period)
    size = max(s.duration / 25, 2.1 / 1440)
    epoch = np.round((time - s.t0) / s.period).astype(int)
    parts = []
    for k in np.unique(epoch):
        x = time - s.t0 - k * s.period
        at = (epoch == k) & (np.abs(x) < reach)
        if (at & (np.abs(x) < s.duration / 2)).sum() < 3:
            continue
        index = np.floor(x[at] / size).astype(int)
        _, index, count = np.unique(index, return_inverse=True, return_counts=True)
        t, f = np.bincount(index, time[at]) / count, np.bincount(index, flat[at]) / count
        x = t - s.t0 - k * s.period
        left, right = x < -0.75 * s.duration, x > 0.75 * s.duration
        if left.sum() >= 8 and right.sum() >= 8:
            side = left | right
            f = f / np.polyval(np.polyfit(x[side], f[side], 1, w=np.sqrt(count[side])), x)
        parts.append((t, f, count, np.abs(x) > 0.75 * s.duration))
    if not parts:
        return None
    time, flux, count, outside = (np.concatenate([p[i] for p in parts]) for i in range(4))
    white = mad((flux[outside] - 1) * np.sqrt(count[outside]))
    chunk = max(int(s.duration / size), 2)
    quiet = flux[outside][: outside.sum() // chunk * chunk].reshape(-1, chunk)
    expected = white * np.sqrt((1 / count[outside][: quiet.size].reshape(-1, chunk)).sum(1)) / chunk
    slow = max(1.0, float(np.sqrt(np.mean(((quiet.mean(1) - 1) / expected) ** 2)))) if len(quiet) >= 4 else 1.0
    return {"time": time, "flux": flux, "error": white / np.sqrt(count) * slow, "red_noise": slow, "transits": len(parts)}


def axis_ratio(period, rho):
    return 4.2069 * (rho * period**2) ** (1 / 3)


def model(x, time):
    t0, period, log_ratio, impact, log_rho, u1, u2, level = x
    scaled = axis_ratio(period, np.exp(log_rho))
    tilt = np.degrees(np.arccos(min(impact / scaled, 1)))
    return level * light_curve(time, t0, period, np.exp(log_ratio), scaled, tilt, 0.0, 90.0, [u1, u2], "quadratic")


class Problem:
    def __init__(self, data, s, star):
        self.data, self.star = data, star
        self.dark = limb_darkening(star["teff"], star["logg"])
        middle = np.round((np.median(data["time"]) - s.t0) / s.period)
        self.t0, self.period, self.duration = s.t0 + middle * s.period, s.period, s.duration
        self.depth = max(s.depth, 1e-6)
        self.low = np.array([self.t0 - s.duration, s.period * 0.98, np.log(1e-3), 0, np.log(1e-4), 0, -0.3, 0.98])
        self.high = np.array([self.t0 + s.duration, s.period * 1.02, np.log(0.6), 1.5, np.log(300), 1, 1, 1.02])

    def pulls(self, x):
        star = self.star
        return np.array([(x[4] - np.log(star["rho"])) / star["log_rho_error"], (x[5] - self.dark[0]) / 0.1, (x[6] - self.dark[1]) / 0.1])

    def misses(self, x):
        d = self.data
        return np.r_[(model(x, d["time"]) - d["flux"]) / d["error"], self.pulls(x)]

    def chance(self, x):
        if np.any(x < self.low) or np.any(x > self.high) or x[3] > 1 + np.exp(x[2]) or x[5] + x[6] > 1:
            return -np.inf
        if axis_ratio(x[1], np.exp(x[4])) < 1 + np.exp(x[2]):
            return -np.inf
        return -0.5 * np.sum(self.misses(x) ** 2)

    def quick(self):
        scale = np.array([self.duration / 10, self.period * 1e-4, 0.1, 0.2, 0.2, 0.1, 0.1, 1e-4])
        rho = np.clip(np.log(self.star["rho"]), self.low[4] + 0.1, self.high[4] - 0.1)
        tries = []
        for impact in (0.1, 0.5, 0.85):
            start = [self.t0, self.period, np.log(np.sqrt(self.depth)), impact, rho, *self.dark, 1]
            start = np.clip(start, self.low + 1e-9, self.high - 1e-9)
            tries.append(least_squares(self.misses, start, bounds=(self.low, self.high), x_scale=scale))
        return min(tries, key=lambda r: r.cost)

    def sample(self, start, seed=0, chunk=1500, most=15000):
        rng = np.random.default_rng(seed)
        spread = np.array([self.duration / 100, self.period * 1e-5, 0.02, 0.05, 0.05, 0.03, 0.03, 1e-5])
        first = []
        while len(first) < WALKERS:
            x = start + spread * rng.normal(size=8)
            x[3] = abs(x[3])
            if np.isfinite(self.chance(x)):
                first.append(x)
            elif rng.random() < 0.02:
                start = np.clip(start, self.low + 2 * spread, self.high - 2 * spread)
                spread = spread * 0.9
        moves = [(emcee.moves.DEMove(), 0.8), (emcee.moves.DESnookerMove(), 0.2)]
        sampler = emcee.EnsembleSampler(WALKERS, 8, self.chance, moves=moves)
        sampler.random_state = np.random.RandomState(seed).get_state()
        state, done = np.array(first), False
        while sampler.iteration < most and not done:
            state = sampler.run_mcmc(state, chunk, skip_initial_state_check=True)
            lag = sampler.get_autocorr_time(tol=0)
            done = bool(np.all(np.isfinite(lag)) and sampler.iteration > 50 * lag.max())
        lag = float(np.nanmax(lag)) if np.isfinite(lag).any() else np.nan
        return sampler.get_chain(discard=sampler.iteration // 3, flat=True, thin=10), done, lag


def derived(x, star, rng):
    x = np.atleast_2d(x)
    ratio, impact, scaled = np.exp(x[:, 2]), x[:, 3], axis_ratio(x[:, 1], np.exp(x[:, 4]))
    radius = np.abs(rng.normal(star["radius"], star["radius_error"], len(x)))
    sin_tilt = np.sqrt(1 - np.minimum(impact / scaled, 1) ** 2)
    chord = np.sqrt(np.maximum((1 + ratio) ** 2 - impact**2, 0)) / scaled / sin_tilt
    return {"t0": x[:, 0], "period": x[:, 1], "radius_ratio": ratio, "impact": impact, "axis_ratio": scaled,
            "depth_ppm": np.array([1e6 * (1 - model(np.r_[v[:7], 1], v[:1])[0]) for v in x]),
            "duration_hours": 24 * x[:, 1] / np.pi * np.arcsin(np.minimum(chord, 1)),
            "planet_radius": ratio * radius * EARTHS_PER_SUN, "distance_au": scaled * radius / SUNS_PER_AU,
            "temperature": rng.normal(star["teff"], star["teff_error"], len(x)) * np.sqrt(0.5 / scaled)}


def fit(curve, signals, number, star, full=True, seed=0):
    data = windows(curve, signals, number)
    if data is None:
        return {"state": "failed", "reason": "no usable transits"}, None
    problem = Problem(data, signals[number], star)
    best = problem.quick()
    rng = np.random.default_rng(seed)
    out = {"state": "quick", "transits": data["transits"], "red_noise": data["red_noise"],
           "chi2": float(np.mean(problem.misses(best.x)[:-3] ** 2)), "flags": list(star["notes"])}
    centre = {k: float(v[0]) for k, v in derived(best.x, star | {"radius_error": 0.0, "teff_error": 0.0}, rng).items()}
    out["values"] = {k: {"value": v} for k, v in centre.items()}
    if full:
        chain, done, lag = problem.sample(best.x, seed)
        out |= {"state": "converged" if done else "not converged", "autocorrelation": lag}
        if done:
            chain = chain[rng.choice(len(chain), min(len(chain), 4000), replace=False)]
            spread = derived(chain, star, rng)
            for name, values in spread.items():
                low, middle, high = np.percentile(values, [15.87, 50, 84.13])
                out["values"][name] = {"value": float(middle), "minus": float(middle - low), "plus": float(high - middle)}
            if np.mean(spread["impact"] + spread["radius_ratio"] > 1) > 0.05:
                out["flags"].append("grazing")
                out["values"]["planet_radius"] = {"lower_limit": float(np.percentile(spread["planet_radius"], 5))}
    elif centre["impact"] + centre["radius_ratio"] > 1:
        out["flags"].append("grazing")
    size = out["values"]["planet_radius"]
    if size.get("value", size.get("lower_limit")) > TOO_BIG:
        out["flags"].append("too_big_for_a_planet")
    return out, (problem, best.x)
