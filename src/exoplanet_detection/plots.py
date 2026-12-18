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


def panel(ax, curve, row):
    time, flux, _ = normalise(curve)
    folded = np.isfinite(row["period"]) and np.isfinite(row["epoch"])
    if not folded:
        ax.plot(*bin_time(time, flux, 30), ".", ms=2, color="0.3")
        return
    period = row["period"]
    phase = phase_days(time, period, row["epoch"]) / period
    flat, _ = detrend(time, flux, 1.0, np.abs(phase) < min(0.1, 0.15 / period))
    edges = np.linspace(-0.5, 0.5, 201)
    where = np.digitize(phase, edges)
    level = [np.nanmedian(flat[where == k]) if (where == k).any() else np.nan for k in range(1, 201)]
    ax.plot((edges[:-1] + edges[1:]) / 2, level, ".", ms=2, color="C0")


def contact_sheet(rows, load, path, title, columns=6):
    height = int(np.ceil(len(rows) / columns))
    fig, axes = plt.subplots(height, columns, figsize=(3 * columns, 2 * height), constrained_layout=True, squeeze=False)
    for ax in axes.flat:
        ax.tick_params(labelsize=6)
    for ax, (_, row) in zip(axes.flat, rows.iterrows()):
        try:
            panel(ax, load(row["file"]), row)
        except Exception as e:
            ax.text(0.5, 0.5, str(e)[:40], ha="center", fontsize=6, transform=ax.transAxes)
        found = "" if row["match"] == "n/a" else f" found:{row['match']}"
        ax.set_title(f"{row['tic']} {row['kind']}\nP={row['period']:.3f}{found}", fontsize=7)
    fig.suptitle(title)
    fig.savefig(path, dpi=90)
    plt.close(fig)


def fitted(problem, best, path, title):
    from .fit import model

    data, period, t0 = problem.data, best[1], best[0]
    phase = phase_days(data["time"], period, t0) * 24
    misses = 1e6 * (data["flux"] - model(best, data["time"], data["width"]))
    curve = np.linspace(phase.min(), phase.max(), 600)
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 6), sharex=True, height_ratios=[3, 1], constrained_layout=True)
    top.plot(phase, data["flux"], ".", ms=2, color="0.6")
    top.plot(curve, model(best, t0 + curve / 24), color="C3")
    bottom.plot(phase, misses, ".", ms=2, color="0.6")
    bottom.axhline(0, color="C3")
    top.set(title=title, ylabel="flux")
    bottom.set(xlabel="hours from mid-transit", ylabel="misfit (ppm)")
    fig.savefig(path, dpi=110)
    plt.close(fig)
