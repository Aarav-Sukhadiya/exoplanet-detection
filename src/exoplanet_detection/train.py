import json

import numpy as np
import pandas as pd
import torch
import xgboost as xgb

from . import baseline, cnn
from .baseline import FIXED, MODELS, feature_names, folds, load_examples, matrix, targets, weights
from .data import DATA
from .evaluate import gain, scores, table

SEEDS = 3


def load_injected(folder=DATA):
    rows = pd.read_csv(folder / "injected.csv")
    views = np.load(folder / "injected_views.npz")
    return rows, views["level"], views["filled"]


def stack(*parts):
    rows = pd.concat([p[0] for p in parts], ignore_index=True)
    return rows, np.concatenate([p[1] for p in parts]), np.concatenate([p[2] for p in parts])


def take(part, where):
    return part[0][where].reset_index(drop=True), part[1][where], part[2][where]


def without(injected, groups):
    used = injected[0]["group"].isin(groups) | injected[0]["donor_group"].isin(groups)
    return take(injected, ~used.to_numpy())


def scaled_weights(rows, share):
    weight = weights(rows)
    fake = rows["kind"].eq("injected").to_numpy()
    weight[fake] *= share
    total = pd.Series(weight).groupby(rows["label"].to_numpy()).transform("sum").to_numpy()
    weight = weight / total
    return (weight / weight.mean()).astype(np.float32)


def tree_fold(fit, rest, names, settings, rounds, share):
    model = xgb.train(FIXED | settings, matrix(fit[0], names, scaled_weights(fit[0], share)), rounds)
    return model.predict(matrix(rest[0], names))


def net_fold(fit, rest, names, share):
    scaler = cnn.Scaler(fit[0][names].to_numpy(float))
    inner, held = folds(fit[0], 8)[0]
    real = np.isin(np.arange(len(fit[0])), held) & fit[0]["kind"].ne("injected").to_numpy()
    groups = set(fit[0].loc[real, "group"])
    clash = fit[0]["group"].isin(groups).to_numpy()
    if "donor_group" in fit[0]:
        clash |= fit[0]["donor_group"].isin(groups).to_numpy()
    learn, stop = take(fit, ~clash), take(fit, real)
    learn_pack = list(cnn.pack(*learn, scaler, names))
    learn_pack[3] = scaled_weights(learn[0], share)
    stop_pack, rest_pack = cnn.pack(*stop, scaler, names), cnn.pack(*rest, scaler, names)
    nets = [cnn.fit(learn_pack, stop_pack, seed)[0] for seed in range(SEEDS)]
    return np.mean([cnn.chances(n, rest_pack) for n in nets], axis=0), nets, scaler


def log_loss(rows, chance):
    picked = np.clip(chance[np.arange(len(chance)), targets(rows)], 1e-9, 1)
    return float(-np.average(np.log(picked), weights=weights(rows)))


def soften(chance, heat):
    powered = np.clip(chance, 1e-9, 1) ** (1 / heat)
    return powered / powered.sum(1, keepdims=True)


def blend(tree, net, share):
    return share * net + (1 - share) * tree


def out_of_fold(real, injected, names, settings, rounds, share):
    parts = folds(real[0])
    tree, net = np.zeros((len(real[0]), 4)), np.zeros((len(real[0]), 4))
    for fit, held in parts:
        rest = take(real, np.isin(np.arange(len(real[0])), held))
        data = take(real, np.isin(np.arange(len(real[0])), fit))
        if share:
            data = stack(data, without(injected, set(rest[0]["group"])))
        tree[np.sort(held)] = tree_fold(data, rest, names, settings, rounds, share)
        net[np.sort(held)] = net_fold(data, rest, names, share)[0]
    return tree, net


def run(folder=DATA):
    rows, level, filled = load_examples(folder)
    everything = (rows, level, filled)
    names = feature_names(rows)
    train = take(everything, rows["split"].eq("train").to_numpy())
    check = take(everything, rows["split"].eq("validation").to_numpy())
    _, report = baseline.train(rows)
    print("baseline settings", report["settings"], "cv loss", round(report["cv_loss"], 4), flush=True)
    injected = load_injected(folder)
    held = {}
    for share in (0.0, 0.3, 1.0):
        tree, net = out_of_fold(train, injected, names, report["settings"], report["rounds"], share)
        held[share] = (tree, net)
        for name, chance in (("tree", tree), ("net", net)):
            got = scores(targets(train[0]), chance)
            print(f"injected={share} {name} loss={log_loss(train[0], chance):.4f} macro_f1={got['macro_f1']:.4f}", flush=True)
    tree_share = min(held, key=lambda s: log_loss(train[0], held[s][0]))
    net_share = min(held, key=lambda s: log_loss(train[0], held[s][1]))
    tree, net = held[tree_share][0], held[net_share][1]
    options = [(log_loss(train[0], soften(blend(tree, net, w), h)), w, h) for w in np.linspace(0, 1, 21) for h in np.linspace(0.6, 2, 29)]
    loss, weight, heat = min(options)
    tree_heat = min((log_loss(train[0], soften(tree, h)), h) for h in np.linspace(0.6, 2, 29))[1]
    full_tree = stack(train, injected) if tree_share else train
    full_net = stack(train, injected) if net_share else train
    model = xgb.train(FIXED | report["settings"], matrix(full_tree[0], names, scaled_weights(full_tree[0], tree_share)), report["rounds"])
    model.save_model(MODELS / "baseline.json")
    net_chance, nets, scaler = net_fold(full_net, check, names, net_share)
    torch.save({"nets": [n.state_dict() for n in nets], "low": scaler.low, "middle": scaler.middle, "high": scaler.high}, MODELS / "network.pt")
    plan = {"features": names, "network_weight": float(weight), "heat": float(heat), "tree_heat": float(tree_heat),
            "tree_injected_share": tree_share, "network_injected_share": net_share, "cv_loss": loss}
    (MODELS / "plan.json").write_text(json.dumps(plan, indent=2))
    tree_chance = model.predict(matrix(check[0], names))
    answers = {"tree": soften(tree_chance, tree_heat), "network": net_chance, "combined": soften(blend(tree_chance, net_chance, weight), heat)}
    truth, group = targets(check[0]), check[0]["group"].to_numpy()
    result = {}
    for name, chance in answers.items():
        numbers, per_class, counts = table(truth, chance, group)
        result[name] = numbers
        print(f"\nvalidation {name}: macro F1 {numbers['macro_f1']:.3f}, log loss {numbers['log_loss']:.3f}, calibration error {numbers['calibration_error']:.3f}")
        print(per_class.round(3).to_string(), "\n", counts.to_string(), flush=True)
    result["combined_over_tree"] = gain(truth, answers["combined"], answers["tree"], group)
    result["plan"] = plan
    (MODELS / "validation.json").write_text(json.dumps(result, indent=2))
    np.savez(MODELS / "validation_chances.npz", name=check[0]["file"].to_numpy(str), number=check[0]["number"], **answers)
    print("\ncombined minus tree:", result["combined_over_tree"], "\nplan:", plan)
    return result
