import json
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .catalogs import COLUMNS, load_catalogs, load_index
from .clean import Rejected
from .data import DATA, download, load
from .search import search

LABELS = ["planet", "eb", "blend", "other"]
BINS = [-5, 8, 9, 10, 11, 12, 13, 25]
MIX = {
    "planet": {"confirmed": 1.0},
    "blend": {"nearby_binary": 1.0},
    "eb": {"planet_like_binary": 0.25, "detached": 0.4, "semi_detached": 0.2, "contact": 0.15},
    "other": {"spotted": 0.3, "pulsating": 0.25, "quiet": 0.3, "artefact": 0.15},
}
SEED = 20261218


def find_conflicts(rows):
    used = rows[rows["label"].isin(LABELS) & rows["source"].ne("fetherolf")]
    labels = used.groupby("tic")["label"].nunique()
    return set(labels[labels > 1].index)


def same_signal(a, b, tolerance=0.002):
    ratio = np.where(a > b, a / b, b / a)
    return (np.abs(ratio - 1) < tolerance) | (np.abs(ratio / 2 - 1) < tolerance)


def group_neighbours(rows, degrees=0.1):
    ra, dec = np.radians(rows["ra"].to_numpy(float)), np.radians(rows["dec"].to_numpy(float))
    known = np.flatnonzero(np.isfinite(ra) & np.isfinite(dec))
    xyz = np.c_[np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)][known]
    pairs = cKDTree(xyz).query_pairs(2 * np.sin(np.radians(degrees) / 2), output_type="ndarray")
    period = rows["period"].to_numpy(float)
    left, right = known[pairs[:, 0]], known[pairs[:, 1]]
    close = same_signal(period[left], period[right])
    star = rows.groupby("tic").ngroup().to_numpy()
    links = np.c_[star[left[close]], star[right[close]]]
    size = star.max() + 1
    graph = coo_matrix((np.ones(len(links)), (links[:, 0], links[:, 1])), shape=(size, size))
    return connected_components(graph, directed=False)[1][star]


def brightness_quota(stars, count):
    share = stars.groupby(["label", "bin"], observed=False).size().unstack(fill_value=0)
    share = share.div(share.sum(axis=1), axis=0).min()
    return np.floor(count * share / share.sum()).astype(int)


def pick_stars(rows, count, rng):
    stars = rows.drop_duplicates("tic").copy()
    stars["bin"] = pd.cut(stars["tmag"], BINS, labels=False)
    stars = stars.dropna(subset=["bin"])
    quota = brightness_quota(stars, count)
    chosen = []
    for label in LABELS:
        for kind, part in MIX[label].items():
            pool = stars[stars["label"].eq(label) & stars["kind"].eq(kind)]
            for level, wanted in quota.items():
                inside = pool[pool["bin"].eq(level)]
                take = min(len(inside), int(round(wanted * part)))
                chosen += list(rng.permutation(inside["tic"].to_numpy())[:take])
    return set(chosen)


def assign_splits(rows, rng, shares=(0.7, 0.15, 0.15)):
    groups = rows.groupby("group")["label"].agg(lambda x: "+".join(sorted(set(x))))
    split = {}
    for _, names in groups.groupby(groups):
        order = rng.permutation(names.index.to_numpy())
        cuts = np.round(np.cumsum(shares)[:2] * len(order)).astype(int)
        for name, part in zip(["train", "validation", "test"], np.split(order, cuts)):
            split.update(dict.fromkeys(part, name))
    return rows["group"].map(split)


def quiet_stars(index, taken, count, rng):
    from astroquery.mast import Catalogs

    free = np.setdiff1d(index["tic"].unique(), np.fromiter(taken, int))
    names = rng.choice(free, min(count, len(free)), replace=False)
    parts = [Catalogs.query_criteria(catalog="TIC", ID=[int(t) for t in part]).to_pandas()
             for part in np.array_split(names, max(count // 250, 1))]
    tic = pd.concat(parts)
    tic = tic[tic["objType"].eq("STAR") & tic["Tmag"].notna()]
    out = pd.DataFrame({"tic": tic["ID"].astype(int), "tmag": tic["Tmag"], "ra": tic["ra"], "dec": tic["dec"]})
    out["label"], out["kind"], out["source"], out["note"] = "other", "quiet", "no_catalogue", ""
    out["period"] = out["epoch"] = np.nan
    return out[COLUMNS]


def build(count=200, folder=DATA):
    rng = np.random.default_rng(SEED)
    index = load_index()
    toi, ebs, variables, every_variable = load_catalogs()
    flagged = set(toi["tic"]) | set(ebs["tic"])
    variables = variables[~variables["tic"].isin(flagged)]
    rows = pd.concat([toi, ebs, variables], ignore_index=True)
    conflicts = find_conflicts(rows)
    rows[rows["tic"].isin(conflicts)].to_csv(folder / "conflicts.csv", index=False)
    toi[toi["label"].eq("candidate") & toi["tic"].isin(index["tic"])].to_csv(folder / "candidates.csv", index=False)
    hidden = set(rows.loc[rows["label"].isin(["candidate", "unused"]), "tic"])
    periodic = rows["kind"].isin(["spotted", "pulsating"]) | rows["period"].between(0.4, 13)
    pool = rows[rows["label"].isin(LABELS) & ~rows["tic"].isin(conflicts | hidden) & periodic]
    quiet = quiet_stars(index, flagged | every_variable, 1500, rng)
    pool = pd.concat([pool, quiet], ignore_index=True).drop_duplicates(["tic", "period"])
    pool = pool[pool["tic"].isin(index["tic"])].reset_index(drop=True)
    pool["group"] = group_neighbours(pool)
    chosen = pool[pool["tic"].isin(pick_stars(pool, count, rng))].copy()
    files = index[index["tic"].isin(chosen["tic"])].sample(frac=1, random_state=SEED).drop_duplicates("tic")
    manifest = chosen.merge(files, on="tic")
    manifest["split"] = assign_splits(manifest, rng)
    manifest = manifest.sort_values(["label", "kind", "tic"]).reset_index(drop=True)
    manifest.to_csv(folder / "manifest.csv", index=False)
    summary = {"sectors": sorted(int(s) for s in index["sector"].unique()), "conflicting_stars": len(conflicts),
               "available_stars": pool.drop_duplicates("tic")["label"].value_counts().to_dict()}
    (folder / "manifest.json").write_text(json.dumps(summary, indent=2))
    return manifest, summary


def check_one(name, periods):
    out = {"file": name, "state": "failed", "reason": "", "match": "", "found": ""}
    try:
        curve = load(DATA / "raw" / name)
        found, best = search(curve, threads=1)
    except (Rejected, OSError) as e:
        return out | {"reason": str(e)}
    out |= {"tmag_header": curve.meta["tmag"], "crowdsap": curve.meta["crowdsap"], "points": len(curve.time)}
    out["state"] = "signal" if found else "none"
    out["found"] = " ".join(f"{s.period:.5f}" for s in found)
    strongest = found[0] if found else best
    if strongest:
        out |= strongest.as_dict() | {"flags": " ".join(strongest.flags)}
    kinds = [match_period(s.period, p) for s in found for p in periods]
    out["match"] = next((k for k in ["exact", "alias"] if k in kinds), "no") if periods else "n/a"
    return out


def match_period(found, known, tolerance=0.01):
    if abs(found / known - 1) < tolerance:
        return "exact"
    return "alias" if any(abs(found / (known * r) - 1) < tolerance for r in (0.5, 2, 1 / 3, 3)) else "no"


def fetch(manifest, workers=6):
    failures = {}
    with ThreadPoolExecutor(workers) as pool:
        jobs = {pool.submit(download, name): name for name in manifest["file"].unique()}
        for done, job in enumerate(as_completed(jobs), 1):
            if job.exception():
                failures[jobs[job]] = str(job.exception())
            if done % 50 == 0:
                print(f"{done}/{len(jobs)} downloaded, {len(failures)} failed", flush=True)
    return failures


def check(manifest, workers=8):
    stars = manifest.groupby("file")["period"].agg(lambda p: [x for x in p if np.isfinite(x)])
    with ProcessPoolExecutor(workers) as pool:
        result = pd.DataFrame(pool.map(check_one, stars.index, stars, chunksize=4))
    result.to_csv(DATA / "check.csv", index=False)
    return result
