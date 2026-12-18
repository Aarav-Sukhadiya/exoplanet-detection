import json
from pathlib import Path

import numpy as np
import pandas as pd
import transitleastsquares

from .data import DATA

SUN_DENSITY_LOGG = 4.438
COLUMNS = ["Teff", "e_Teff", "logg", "rad", "e_rad", "rho", "e_rho"]


def ask_tic(tics):
    from astroquery.mast import Catalogs

    table = Catalogs.query_criteria(catalog="TIC", ID=[int(t) for t in tics]).to_pandas()
    return {int(r["ID"]): {c: None if pd.isna(r[c]) else float(r[c]) for c in COLUMNS} for _, r in table.iterrows()}


def look_up(tics, folder=DATA / "tic"):
    folder.mkdir(parents=True, exist_ok=True)
    missing = [t for t in tics if not (folder / f"{t}.json").exists()]
    for part in np.array_split(missing, len(missing) // 200 + 1) if missing else []:
        try:
            for tic, row in ask_tic(part).items():
                (folder / f"{tic}.json").write_text(json.dumps(row))
        except Exception as e:
            print(f"TIC lookup failed, using file header values: {e}")
    return {t: json.loads((folder / f"{t}.json").read_text()) for t in tics if (folder / f"{t}.json").exists()}


def star_facts(meta, row=None):
    row, notes = row or {}, []

    def pick(name, backup, default):
        for value in (row.get(name), backup):
            if value is not None and np.isfinite(value) and value > 0:
                return float(value), True
        return default, False

    radius, known_radius = pick("rad", meta["radius"], 1.0)
    teff, known_teff = pick("Teff", meta["teff"], 5772.0)
    logg, known_logg = pick("logg", meta["logg"], SUN_DENSITY_LOGG)
    radius_error = max(row.get("e_rad") or 0.08 * radius, 0.03 * radius)
    rho = row.get("rho") or 10 ** (logg - SUN_DENSITY_LOGG) / radius
    rho_error = max((row.get("e_rho") or 0.35 * rho) / rho, 0.1)
    if not (known_radius and known_teff):
        notes.append("star_properties_assumed")
    if not known_radius or not (known_logg or row.get("rho")):
        rho_error = max(rho_error, 1.0)
    return {"radius": radius, "radius_error": radius_error, "teff": teff,
            "teff_error": max(row.get("e_Teff") or 0.03 * teff, 0.01 * teff), "logg": logg, "rho": rho,
            "log_rho_error": min(rho_error, 1.0), "notes": notes}


def limb_darkening(teff, logg):
    table = pd.read_csv(Path(transitleastsquares.__file__).parent / "ld_claret_tess.csv")
    far = ((table["Teff"] - teff) / 200) ** 2 + ((table["logg"] - logg) / 0.5) ** 2
    row = table.loc[far.idxmin()]
    return float(row["a"]), float(row["b"])
