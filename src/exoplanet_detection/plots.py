import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from .clean import bin_time, detrend, normalise, transit_mask
from .search import phase_days


def diagnostic(curve, signals, path, title):
    time, flux, _ = normalise(curve)
    mask = np.zeros(len(time), bool)
    for s in signals:
        mask |= transit_mask(time, s.period, s.t0, s.duration)
    flat, trend = detrend(time, flux, max([1.0] + [3 * s.duration for s in signals]), mask)
    good = np.isfinite(flat)
    time, flux, flat, trend = time[good], flux[good], flat[good], trend[good]
    rows = 2 + len(signals)
    fig, axes = plt.subplots(rows, 1, figsize=(11, 2.6 * rows), constrained_layout=True)
    axes[0].plot(time, flux, ",", color="0.5")
    axes[0].plot(time, trend, lw=1, color="C1")
    axes[0].set(title=title, ylabel="flux")
    axes[1].plot(*bin_time(time, flat), ".", ms=2, color="0.3")
    axes[1].set(xlabel="time (BTJD days)", ylabel="detrended")
    for i, s in enumerate(signals):
        axes[1].plot(time[transit_mask(time, s.period, s.t0, s.duration, 1)],
                     np.full(transit_mask(time, s.period, s.t0, s.duration, 1).sum(), flat.min()), "|", color=f"C{i}")
        phase = phase_days(time, s.period, s.t0) * 24
        near = np.abs(phase) < 72 * s.duration
        order = np.argsort(phase[near])
        ax = axes[2 + i]
        ax.plot(phase[near], flat[near], ",", color="0.6")
        edges = np.linspace(-72 * s.duration, 72 * s.duration, 61)
        where = np.digitize(phase[near], edges)
        centre = [(edges[k - 1] + edges[k]) / 2 for k in range(1, 61) if (where == k).any()]
        level = [np.median(flat[near][where == k]) for k in range(1, 61) if (where == k).any()]
        ax.plot(centre, level, "o", ms=3, color=f"C{i}")
        ax.set(xlabel="hours from mid-transit", ylabel="flux",
               title=f"P={s.period:.4f} d  depth={s.depth * 1e6:.0f} ppm  SNR={s.snr:.1f}  SDE={s.sde:.1f}  {' '.join(s.flags)}")
    fig.savefig(path, dpi=110)
    plt.close(fig)
