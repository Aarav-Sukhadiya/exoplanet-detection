from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np
import pandas as pd

from .clean import Rejected
from .data import DATA, load
from .search import search


def upside_down(name):
    try:
        curve = load(DATA / "raw" / name)
        middle = np.median(curve.flux)
        found, best = search(replace(curve, flux=2 * middle - curve.flux), threads=1)
    except (Rejected, OSError) as e:
        return {"file": name, "state": "failed", "reason": str(e)}
    out = {"file": name, "state": "signal" if found else "none", "sde": 0.0, "snr": 0.0}
    return out | ({"sde": best.sde, "snr": best.snr, "period": best.period} if best else {})


def run(stars, folder=DATA, workers=10):
    quiet = stars[stars["kind"].eq("uncatalogued") & ~stars["split"].eq("test")]
    with ProcessPoolExecutor(workers) as pool:
        result = pd.DataFrame(pool.map(upside_down, quiet["file"], chunksize=4))
    result.to_csv(folder / "false_alarms.csv", index=False)
    return result
