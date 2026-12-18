import re
import time as clock
from dataclasses import dataclass, field
from pathlib import Path
from uuid import uuid4

import numpy as np
import requests
from astropy.io import fits

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
MAST = "https://mast.stsci.edu/api/v0.1/Download/file/?uri=mast:TESS/product/"
AWS = "https://stpubdata.s3.amazonaws.com/tess/public/tid/"
NAME = re.compile(r"tess\d+-s(\d{4})-(\d{16})-\d{4}-s_lc\.fits")


@dataclass
class Curve:
    tic: int
    sector: int
    time: np.ndarray
    flux: np.ndarray
    err: np.ndarray
    col: np.ndarray
    row: np.ndarray
    meta: dict = field(default_factory=dict)


def parse_name(name):
    match = NAME.fullmatch(name)
    if not match:
        raise ValueError(f"not a 2-minute light curve: {name}")
    return int(match[2]), int(match[1])


def aws_link(name):
    tic, sector = parse_name(name)
    digits = f"{tic:016d}"
    return AWS + "/".join([f"s{sector:04d}", *(digits[k:k + 4] for k in range(0, 16, 4)), name])


def is_valid_fits(path):
    try:
        with fits.open(path) as hdus:
            return len(hdus) > 1 and len(hdus[1].data) > 0
    except Exception:
        return False


def download(name, folder=DATA / "raw", tries=4):
    parse_name(name)
    path = Path(folder) / name
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(f".{uuid4().hex}.part")
    error = None
    for attempt in range(tries):
        try:
            reply = requests.get(aws_link(name) if attempt % 2 == 0 else MAST + name, timeout=(20, 60))
            reply.raise_for_status()
            part.write_bytes(reply.content)
            if not is_valid_fits(part):
                raise OSError("incomplete or corrupt file")
            part.rename(path)
            return path
        except (requests.RequestException, OSError) as e:
            error = e
            part.unlink(missing_ok=True)
            if attempt + 1 < tries:
                clock.sleep(2**attempt)
    raise OSError(f"{name}: {error}")


def number(header, key):
    value = header.get(key)
    return float(value) if isinstance(value, (int, float)) else np.nan


def load(path):
    with fits.open(path) as hdus:
        head, lc, table = hdus[0].header, hdus[1].header, hdus[1].data
        good = (table["QUALITY"] == 0) & np.isfinite(table["TIME"]) & np.isfinite(table["PDCSAP_FLUX"])
        columns = ["TIME", "PDCSAP_FLUX", "PDCSAP_FLUX_ERR", "MOM_CENTR1", "MOM_CENTR2"]
        time, flux, err, col, row = (np.asarray(table[c][good], dtype=float) for c in columns)
        col = col - np.asarray(table["POS_CORR1"][good], dtype=float)
        row = row - np.asarray(table["POS_CORR2"][good], dtype=float)
        meta = {
            "tmag": number(head, "TESSMAG"),
            "teff": number(head, "TEFF"),
            "radius": number(head, "RADIUS"),
            "logg": number(head, "LOGG"),
            "ra": number(head, "RA_OBJ"),
            "dec": number(head, "DEC_OBJ"),
            "camera": head.get("CAMERA"),
            "ccd": head.get("CCD"),
            "crowdsap": number(lc, "CROWDSAP"),
            "cadences": len(good),
        }
        return Curve(int(head["TICID"]), int(head["SECTOR"]), time, flux, err, col, row, meta)
