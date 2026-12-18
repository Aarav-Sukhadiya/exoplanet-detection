import io
from pathlib import Path

import numpy as np
import pandas as pd

from .data import DATA, NAME

BTJD_ZERO = 2457000.0
BKJD_ZERO = 2454833.0
ARTEFACT = (r"instrument|scattered light|momentum dump|systematic|column effect|asteroid|not recovered|not found|not seen"
            r"|unable to be recovered|not been recovered|not identified|(?:no|lack of)[^;]*detection|low s/?nr?\b|low mes"
            r"|variability|likely sv|as sv|fa/sv|pulsation|rotator")
REAL_SIGNAL = (r"phantom|same signal|same tess pixel|in pixel|match to|planet|\bneb\b|\beb\b|neighbo|nearby|may be on|could be on"
               r"|could also be around|combination of|candidate")
COLUMNS = ["tic", "label", "kind", "source", "period", "epoch", "tmag", "ra", "dec", "note"]


def to_btjd(value, system):
    zero = {"BJD": 0.0, "BTJD": BTJD_ZERO, "BKJD": BKJD_ZERO}[system]
    return value + zero - BTJD_ZERO


def read_vizier(path):
    tables = {}
    for block in Path(path).read_text().split("#Table\t")[1:]:
        name = block.split(":", 1)[0].strip()
        lines = [x for x in block.splitlines()[1:] if x.strip() and not x.startswith("#")]
        if len(lines) < 4:
            continue
        frame = pd.read_csv(io.StringIO("\n".join([lines[0]] + lines[3:])), sep="\t", dtype=str)
        tables[name] = frame.apply(lambda c: c.str.strip())
    return tables


def numeric(frame, names):
    return {new: pd.to_numeric(frame[old], errors="coerce") for new, old in names.items()}


def label_toi(toi):
    angle = pd.Series(toi["RA"].astype(str)).str.split(":", expand=True).astype(float)
    dec = pd.Series(toi["Dec"].astype(str))
    parts = dec.str.lstrip("+-").str.split(":", expand=True).astype(float)
    sign = np.where(dec.str.startswith("-"), -1, 1)
    out = pd.DataFrame({
        "tic": toi["TIC ID"].astype(int),
        "period": pd.to_numeric(toi["Period (days)"], errors="coerce"),
        "epoch": to_btjd(pd.to_numeric(toi["Epoch (BJD)"], errors="coerce"), "BJD"),
        "tmag": pd.to_numeric(toi["TESS Mag"], errors="coerce"),
        "ra": 15 * (angle[0] + angle[1] / 60 + angle[2] / 3600),
        "dec": sign * (parts[0] + parts[1] / 60 + parts[2] / 3600),
        "note": toi["Comments"].fillna(""),
        "source": "exofop",
    })
    verdict, note = toi["TFOPWG Disposition"], out["note"]
    hedge = note.str.contains(r"(?:possibl|potential|likely|probabl|suspect|maybe|could be|may be|\?)[^;]*\b(?:NEB|BEB|EB)\b", case=False)
    nearby = note.str.contains(r"\b(?:NEB|BEB)\b")
    binary = note.str.contains(r"\bFP/(?:EB|SEB\d?|SB\d?)\b|retired as (?:EB|SB\d?)\b")
    artefact = note.str.contains(ARTEFACT, case=False) & ~note.str.contains(REAL_SIGNAL, case=False)
    out["label"], out["kind"] = "unused", "unclear_false_positive"
    rules = [
        (verdict.isin(["CP", "KP"]), "planet", "confirmed"),
        (verdict.isin(["PC", "APC"]) | verdict.isna(), "candidate", "candidate"),
        (verdict.eq("FA"), "unused", "unclear_false_alarm"),
        (verdict.eq("FA") & artefact, "other", "artefact"),
        (verdict.eq("FP") & nearby & ~binary & ~hedge, "blend", "nearby_binary"),
        (verdict.eq("FP") & binary & ~nearby & ~hedge, "eb", "planet_like_binary"),
    ]
    for where, label, kind in rules:
        out.loc[where, ["label", "kind"]] = [label, kind]
    return out[COLUMNS]


def label_ebs(table):
    out = pd.DataFrame(numeric(table, {"tic": "TIC", "period": "Per", "epoch": "BJD0", "tmag": "Tmag", "ra": "RAJ2000", "dec": "DEJ2000"}))
    morph = pd.to_numeric(table["Morph"], errors="coerce")
    out["tic"] = out["tic"].astype(int)
    out["label"], out["source"], out["note"] = "eb", "tess_eb", "morph=" + morph.astype(str)
    out["kind"] = np.where(morph < 0.5, "detached", np.where(morph < 0.7, "semi_detached", "contact"))
    return out[COLUMNS]


def label_variables(table):
    values = numeric(table, {"tic": "TIC", "period": "Pvar", "tmag": "Tmag", "ra": "RAJ2000", "dec": "DEJ2000",
                             "power": "Power", "teff": "Teff", "radius": "Rs"})
    out = pd.DataFrame(values).dropna(subset=["tic"])
    out["tic"] = out["tic"].astype(int)
    out["epoch"], out["label"], out["source"], out["note"] = np.nan, "other", "fetherolf", ""
    spotted = out["period"].between(1, 13) & out["power"].gt(0.3) & out["teff"].lt(6500) & out["radius"].lt(3)
    pulsing = out["period"].lt(0.4) & out["power"].gt(0.1) & out["teff"].between(6500, 9500)
    out["kind"] = np.select([spotted, pulsing], ["spotted", "pulsating"], "variable_unused")
    out.loc[out["kind"].eq("variable_unused"), "label"] = "unused"
    return out[COLUMNS]


def load_index(folder=DATA / "sectors"):
    rows = []
    for path in sorted(Path(folder).glob("*.sh")):
        rows += [(int(m[2]), int(m[1]), m[0]) for m in NAME.finditer(path.read_text())]
    return pd.DataFrame(rows, columns=["tic", "sector", "file"]).drop_duplicates("file")


def load_catalogs(folder=DATA / "catalogs"):
    toi = label_toi(pd.read_csv(folder / "exofop_toi.csv"))
    ebs = label_ebs(read_vizier(folder / "tess_ebs.tsv")["J_ApJS_258_16_tess-ebs"])
    tables = read_vizier(folder / "variables.tsv")
    single = label_variables(tables["J_ApJS_268_4_table1"])
    every = {int(t) for frame in tables.values() if "TIC" in frame for t in frame["TIC"].dropna()}
    return toi, ebs, single, every
