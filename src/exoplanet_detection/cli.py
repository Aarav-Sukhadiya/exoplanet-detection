import argparse
import json
from pathlib import Path

from .clean import Rejected
from .data import ROOT, download, load
from .plots import diagnostic
from .search import search


def analyse(path, threads=4, out=ROOT / "outputs"):
    try:
        curve = load(path)
        found, best = search(curve, threads=threads)
    except Rejected as e:
        return {"file": Path(path).name, "state": "failed", "reason": str(e)}
    state = "signal" if found else "no significant signal"
    out.mkdir(exist_ok=True)
    diagnostic(curve, found or [s for s in [best] if s], out / f"{curve.tic}_s{curve.sector}.png", f"TIC {curve.tic} sector {curve.sector}: {state}")
    return {"tic": curve.tic, "sector": curve.sector, "state": state,
            "signals": [s.as_dict() for s in found], "strongest": best.as_dict() if best else None}


def main():
    parser = argparse.ArgumentParser(prog="exodet")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("search", help="search one 2-minute light curve for dips")
    run.add_argument("name", help="FITS path or MAST file name")
    run.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    path = Path(args.name)
    print(json.dumps(analyse(path if path.exists() else download(args.name), args.threads), indent=2))
