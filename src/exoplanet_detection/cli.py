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


def examples_step(args):
    from . import examples

    stars, rows = examples.run(pd.read_csv(DATA / "manifest.csv"))
    print(stars.groupby(["label", "kind"])["state"].value_counts().unstack(fill_value=0))
    print(rows.groupby(["label", "split"]).size().unstack(fill_value=0))


def threshold_step(args):
    from . import threshold

    result = threshold.run(pd.read_csv(DATA / "stars.csv"))
    print(result["state"].value_counts())


def inject_step(args):
    from . import inject

    counts = {"planet": args.planets, "blend": args.blends, "eb": args.ebs}
    rows = inject.run(pd.read_csv(DATA / "stars.csv"), pd.read_csv(DATA / "examples.csv"), counts)
    print(rows["label"].value_counts())


def train_step(args):
    from . import train

    train.run()


def classify_step(args):
    from .classify import Classifier

    path = Path(args.name)
    curve = load(path if path.exists() else download(args.name))
    print(json.dumps(Classifier().star(curve), indent=2))


def fit_step(args):
    from dataclasses import fields

    from .classify import Classifier
    from .fit import fit
    from .plots import fitted
    from .search import Signal
    from .stellar import look_up, star_facts

    path = Path(args.name)
    curve = load(path if path.exists() else download(args.name))
    result = Classifier().star(curve)
    signals = [Signal(**{f.name: s[f.name] for f in fields(Signal)}) for s in result["signals"]]
    star = star_facts(curve.meta, look_up([curve.tic]).get(curve.tic))
    (ROOT / "outputs").mkdir(exist_ok=True)
    for k, s in enumerate(result["signals"]):
        if s["best_guess"] != "planet" and not args.all:
            continue
        s["fit"], drawing = fit(curve, signals, k, star, full=not args.quick)
        if drawing:
            s["plot"] = str(ROOT / "outputs" / f"{curve.tic}_s{curve.sector}_fit{k + 1}.png")
            fitted(*drawing, s["plot"], f"TIC {curve.tic} signal {k + 1}: {s['label']}, P={s['period']:.4f} d")
    print(json.dumps(result | {"star": star}, indent=2))


def fitcheck_step(args):
    from . import fitcheck

    fitcheck.run(args.fakes, args.kinds)


def main():
    parser = argparse.ArgumentParser(prog="exodet")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("search", help="search one 2-minute light curve for dips")
    run.add_argument("name", help="FITS path or MAST file name")
    run.add_argument("--threads", type=int, default=4)
    data = commands.add_parser("dataset", help="build, download or check the labelled dataset")
    data.add_argument("step", choices=["build", "download", "check", "sheets"])
    data.add_argument("--stars", type=int, default=200, help="stars per class")
    commands.add_parser("examples", help="search every star and measure its signals").set_defaults(step_of=examples_step)
    commands.add_parser("threshold", help="count false alarms on upside-down quiet stars").set_defaults(step_of=threshold_step)
    fake = commands.add_parser("inject", help="add fake signals to quiet training stars")
    fake.add_argument("--planets", type=int, default=1200)
    fake.add_argument("--blends", type=int, default=1200)
    fake.add_argument("--ebs", type=int, default=400)
    fake.set_defaults(step_of=inject_step)
    commands.add_parser("train", help="train and compare the models on validation data").set_defaults(step_of=train_step)
    one = commands.add_parser("classify", help="search one star and label every signal")
    one.add_argument("name", help="FITS path or MAST file name")
    one.set_defaults(step_of=classify_step)
    size = commands.add_parser("fit", help="label one star and measure its planet candidates")
    size.add_argument("name", help="FITS path or MAST file name")
    size.add_argument("--quick", action="store_true", help="best values only, no uncertainties")
    size.add_argument("--all", action="store_true", help="fit every signal, not only planet candidates")
    size.set_defaults(step_of=fit_step)
    test = commands.add_parser("fitcheck", help="check fitted values against fake and known planets")
    test.add_argument("--fakes", type=int, default=112)
    test.add_argument("--kinds", nargs="+", default=["fake", "white", "known"], choices=["fake", "white", "known"])
    test.set_defaults(step_of=fitcheck_step)
    args = parser.parse_args()
    if hasattr(args, "step_of"):
        return args.step_of(args)
    if args.command == "dataset":
        return dataset_step(args)
    path = Path(args.name)
    print(json.dumps(analyse(path if path.exists() else download(args.name), args.threads), indent=2))
