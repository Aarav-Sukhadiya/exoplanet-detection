from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace

import numpy as np
import pandas as pd

from .clean import Rejected, mad
from .data import DATA, load
from .dataset import match_period
from .fit import axis_ratio, fit
from .inject import planet_model
from .search import search
from .stellar import limb_darkening, look_up, star_facts

CHECKED = ["period", "radius_ratio", "impact", "depth_ppm", "duration_hours"]


def draw(curve, star, rng):
    noise = mad(np.diff(curve.flux / np.median(curve.flux))) / np.sqrt(2)
    dark = limb_darkening(star["teff"], star["logg"])
    for _ in range(500):
        period, ratio = 10 ** rng.uniform(np.log10(0.6), np.log10(12)), 10 ** rng.uniform(-2.3, -0.7)
        impact = rng.uniform(0, 1 + ratio)
        u = rng.normal(dark, 0.1)
        scaled = axis_ratio(period, star["rho"] * np.exp(rng.normal(0, star["log_rho_error"])))
        if scaled < 1.5 + ratio or u.min() < 0 or u.sum() > 1:
            continue
        hours = 24 * period / np.pi * np.arcsin(min(np.sqrt((1 + ratio) ** 2 - impact**2) / scaled, 1))
        t0 = curve.time[0] + rng.uniform(0, period)
        depth = 1 - planet_model(np.array([t0]), period, t0, ratio, scaled, impact, u)[0]
        if 10 < depth / noise * np.sqrt(hours * 30 * 25 / period) < 400:
            truth = {"period": period, "radius_ratio": ratio, "impact": impact, "depth_ppm": 1e6 * depth, "duration_hours": hours}
            return replace(curve, flux=curve.flux * planet_model(curve.time, period, t0, ratio, scaled, impact, u)), truth
    return None, None


def one(job):
    name, kind, seed, row, truth, periods = job
    out = {"file": name, "kind": kind, "seed": seed, "state": "skipped"}
    try:
        curve = load(DATA / "raw" / name)
        star = star_facts(curve.meta, row)
        if kind == "fake":
            curve, truth = draw(curve, star, np.random.default_rng(seed))
            if curve is None:
                return out
            periods = [truth["period"]]
        found, _ = search(curve, threads=1)
        hit = next((k for k, s in enumerate(found) if match_period(s.period, periods[0]) == "exact"), None)
        if hit is None:
            return out | {"state": "not found"}
        result, _ = fit(curve, found, hit, star, seed=seed)
    except (Rejected, OSError) as e:
        return out | {"reason": str(e)}
    out |= {"state": result["state"], "flags": " ".join(result["flags"]), "snr": found[hit].snr, "transits": result.get("transits"),
            "red_noise": result.get("red_noise"), "chi2": result.get("chi2"), "star_radius": star["radius"]}
    for name, value in result.get("values", {}).items():
        out |= {f"{name}_{k}": v for k, v in value.items()}
    return out | {f"{k}_truth": v for k, v in truth.items()}


def pull(table, name):
    miss = table[f"{name}_truth"] - table[f"{name}_value"]
    return miss / np.where(miss > 0, table[f"{name}_plus"], table[f"{name}_minus"])


def known_planets(manifest):
    toi = pd.read_csv(DATA / "catalogs" / "exofop_toi.csv")
    rows = manifest[manifest["split"].eq("validation") & manifest["label"].eq("planet")]
    jobs = []
    for _, r in rows.iterrows():
        same = toi[toi["TIC ID"].eq(r["tic"]) & ((toi["Period (days)"] / r["period"] - 1).abs() < 1e-3)]
        if len(same):
            t = same.iloc[0]
            truth = {"period": r["period"], "depth_ppm": t["Depth (ppm)"], "duration_hours": t["Duration (hours)"],
                     "planet_radius": t["Planet Radius (R_Earth)"]}
            jobs.append((r["file"], "known", 0, r["tic"], truth, [r["period"]]))
    return jobs


def run(fakes=112, workers=14):
    manifest, stars = pd.read_csv(DATA / "manifest.csv"), pd.read_csv(DATA / "stars.csv")
    quiet = stars[stars["kind"].eq("uncatalogued") & stars["state"].eq("none") & ~stars["split"].eq("test")]
    quiet = quiet.sample(fakes, random_state=0)
    jobs = [(r["file"], "fake", k, r["tic"], None, None) for k, (_, r) in enumerate(quiet.iterrows())] + known_planets(manifest)
    facts = look_up(sorted({int(j[3]) for j in jobs}))
    jobs = [(j[0], j[1], j[2], facts.get(int(j[3])), j[4], j[5]) for j in jobs]
    rows = []
    with ProcessPoolExecutor(workers) as pool:
        for done in as_completed([pool.submit(one, j) for j in jobs]):
            rows.append(done.result())
            if len(rows) % 20 == 0:
                print(f"{len(rows)}/{len(jobs)} fitted", flush=True)
    table = pd.DataFrame(rows).sort_values(["kind", "file"]).reset_index(drop=True)
    table.to_csv(DATA / "fitcheck.csv", index=False)
    print(table.groupby("kind")["state"].value_counts().unstack(fill_value=0))
    good = table[table["state"].eq("converged") & table["kind"].eq("fake")]
    for name in CHECKED:
        p = pull(good, name)
        print(f"fake {name}: inside 1 sigma {np.mean(abs(p) < 1):.2f} (want 0.68), 2 sigma {np.mean(abs(p) < 2):.2f} (want 0.95), median pull {np.median(p):+.2f}")
    real = table[table["state"].eq("converged") & table["kind"].eq("known")]
    for name in ["period", "depth_ppm", "duration_hours", "planet_radius"]:
        ratio = (real[f"{name}_value"] / real[f"{name}_truth"]).dropna()
        print(f"known {name}: fitted / catalogue median {ratio.median():.4f}, middle 68% {ratio.quantile(0.16):.4f} to {ratio.quantile(0.84):.4f}, n={len(ratio)}")
    return table
