import argparse
import json
from pathlib import Path

import pandas as pd

from . import dataset
from .clean import Rejected
from .data import DATA, ROOT, download, load
from .plots import contact_sheet, diagnostic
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


def dataset_step(args):
    if args.step == "build":
        manifest, summary = dataset.build(args.stars)
        print(json.dumps(summary["available_stars"]), f"conflicts: {summary['conflicting_stars']}")
        print(manifest.drop_duplicates("tic").groupby(["label", "kind", "split"]).size().unstack(fill_value=0))
        return
    manifest = pd.read_csv(DATA / "manifest.csv")
    if args.step == "download":
        print(json.dumps(dataset.fetch(manifest), indent=2))
        return
    if args.step == "sheets":
        checked = manifest.drop_duplicates("file").merge(pd.read_csv(DATA / "check.csv", keep_default_na=False)[["file", "match"]], on="file")
        (ROOT / "outputs").mkdir(exist_ok=True)
        for label, rows in checked.groupby("label"):
            rows = rows.sample(min(30, len(rows)), random_state=1).sort_values("kind")
            contact_sheet(rows, lambda name: load(DATA / "raw" / name), ROOT / "outputs" / f"sheet_{label}.png", label)
        return
    result = manifest.drop_duplicates("file").merge(dataset.check(manifest), on="file", suffixes=("", "_found"))
    print(result.groupby(["label", "kind"])[["state", "match"]].value_counts().unstack(fill_value=0))


def main():
    parser = argparse.ArgumentParser(prog="exodet")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("search", help="search one 2-minute light curve for dips")
    run.add_argument("name", help="FITS path or MAST file name")
    run.add_argument("--threads", type=int, default=4)
    data = commands.add_parser("dataset", help="build, download or check the labelled dataset")
    data.add_argument("step", choices=["build", "download", "check", "sheets"])
    data.add_argument("--stars", type=int, default=200, help="stars per class")
    args = parser.parse_args()
    if args.command == "dataset":
        return dataset_step(args)
    path = Path(args.name)
    print(json.dumps(analyse(path if path.exists() else download(args.name), args.threads), indent=2))
