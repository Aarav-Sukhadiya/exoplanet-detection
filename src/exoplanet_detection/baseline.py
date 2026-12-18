import json

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import StratifiedGroupKFold

from .data import DATA, ROOT
from .dataset import LABELS

MODELS = ROOT / "models"
NOT_FEATURES = {"file", "number", "match", "significant", "period", "t0", "duration", "depth", "snr",
                "tic", "label", "kind", "tmag", "group", "split"}
GRID = [{"max_depth": d, "min_child_weight": w, "learning_rate": 0.04} for d in (2, 3, 4, 6) for w in (2, 8)]
FIXED = {"objective": "multi:softprob", "num_class": len(LABELS), "subsample": 0.8, "colsample_bytree": 0.5,
         "reg_lambda": 3.0, "eval_metric": "mlogloss", "tree_method": "hist", "seed": 0}


def feature_names(examples):
    return [c for c in examples.columns if c not in NOT_FEATURES]


def load_examples(folder=DATA):
    examples = pd.read_csv(folder / "examples.csv")
    views = np.load(folder / "views.npz")
    return examples, views["level"], views["filled"]


def targets(examples):
    return examples["label"].map(LABELS.index).to_numpy()


def weights(examples):
    per_star = 1 / examples.groupby("file")["file"].transform("size").to_numpy()
    total = pd.Series(per_star).groupby(examples["label"].to_numpy()).transform("sum").to_numpy()
    weight = per_star / total
    return weight / weight.mean()


def matrix(examples, names, weight=None):
    return xgb.DMatrix(examples[names].to_numpy(float), label=targets(examples), weight=weight, feature_names=names)


def folds(examples, parts=5):
    return list(StratifiedGroupKFold(parts, shuffle=True, random_state=0).split(examples, targets(examples), examples["group"]))


def cross_validate(examples, names, settings, parts):
    chance, rounds = np.zeros((len(examples), len(LABELS))), []
    for fit, held in parts:
        train, rest = examples.iloc[fit], examples.iloc[held]
        check = matrix(rest, names, weights(rest))
        model = xgb.train(FIXED | settings, matrix(train, names, weights(train)), 1500, evals=[(check, "held")],
                          early_stopping_rounds=60, verbose_eval=False)
        chance[held] = model.predict(check, iteration_range=(0, model.best_iteration + 1))
        rounds.append(model.best_iteration + 1)
    loss = -np.average(np.log(np.clip(chance[np.arange(len(chance)), targets(examples)], 1e-9, 1)), weights=weights(examples))
    return loss, int(np.median(rounds)), chance


def train(examples):
    names = feature_names(examples)
    data = examples[examples["split"].eq("train")].reset_index(drop=True)
    parts = folds(data)
    tried = [(*cross_validate(data, names, settings, parts), settings) for settings in GRID]
    loss, rounds, held, settings = min(tried, key=lambda r: r[0])
    model = xgb.train(FIXED | settings, matrix(data, names, weights(data)), rounds)
    MODELS.mkdir(exist_ok=True)
    model.save_model(MODELS / "baseline.json")
    report = {"features": names, "settings": settings, "rounds": rounds, "cv_loss": loss,
              "tried": [{"loss": r[0], "rounds": r[1], **r[3]} for r in tried]}
    (MODELS / "baseline_report.json").write_text(json.dumps(report, indent=2))
    np.save(MODELS / "baseline_held.npy", held)
    return model, report


def load_model():
    model = xgb.Booster()
    model.load_model(MODELS / "baseline.json")
    return model


def predict(model, examples):
    return model.predict(matrix(examples.assign(label=LABELS[0]), model.feature_names))
