from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict

import numpy as np
import pandas as pd

from .clean import Rejected
from .data import DATA, load
from .dataset import match_period
from .features import measure
from .search import MIN_SDE, MIN_SNR, search


def signals_to_use(found, best, label, periods):
    signals = found or ([best] if best else [])
    if label == "other":
        return [(k, "n/a") for k in range(len(signals))]
    used, out = set(), []
    for k, s in enumerate(signals):
        for p in periods:
            kind = match_period(s.period, p)
            if p not in used and kind != "no":
                used.add(p)
                out.append((k, kind))
                break
    return out


def star_examples(job):
    name, label, periods = job
    status = {"file": name, "state": "failed", "reason": "", "significant": 0, "used": 0}
    try:
        curve = load(DATA / "raw" / name)
        found, best = search(curve, threads=1)
        signals = found or ([best] if best else [])
        rows, pictures = [], []
        for k, match in signals_to_use(found, best, label, periods):
            values, picture = measure(curve, signals, k)
            s = signals[k]
            rows.append({"file": name, "number": k, "match": match, "significant": s.sde >= MIN_SDE and s.snr >= MIN_SNR}
                        | {key: v for key, v in asdict(s).items() if key not in ("flags", "sde", "transits")} | values)
            pictures.append(picture)
    except (Rejected, OSError) as e:
        return status | {"reason": str(e)}, [], []
    status |= {"state": "signal" if found else "none", "significant": len(found), "used": len(rows)}
    if best:
        status |= {"best_period": best.period, "best_sde": best.sde, "best_snr": best.snr}
    return status, rows, pictures


def run(manifest, folder=DATA, workers=10):
    jobs = [(name, rows["label"].iloc[0], [p for p in rows["period"] if np.isfinite(p)])
            for name, rows in manifest.groupby("file") if (folder / "raw" / name).exists()]
    stars, rows, pictures = [], [], []
    with ProcessPoolExecutor(workers) as pool:
        for done, (star, found, views) in enumerate(pool.map(star_examples, jobs, chunksize=4), 1):
            stars.append(star)
            rows += found
            pictures += views
            if done % 200 == 0:
                print(f"{done}/{len(jobs)} stars, {len(rows)} examples", flush=True)
    facts = manifest.drop_duplicates("file")[["file", "tic", "label", "kind", "tmag", "group", "split"]]
    stars = pd.DataFrame(stars).merge(facts, on="file")
    examples = pd.DataFrame(rows).merge(facts, on="file", how="left")
    stars.to_csv(folder / "stars.csv", index=False)
    examples.to_csv(folder / "examples.csv", index=False)
    np.savez_compressed(folder / "views.npz", level=np.array([p[0] for p in pictures]), filled=np.array([p[1] for p in pictures]))
    return stars, examples
