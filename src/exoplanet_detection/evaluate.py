import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, log_loss, precision_recall_fscore_support

from .dataset import LABELS


def calibration_error(truth, chance, bins=10):
    top, right = chance.max(1), chance.argmax(1) == truth
    index = np.minimum((top * bins).astype(int), bins - 1)
    return sum(abs(top[index == k].mean() - right[index == k].mean()) * (index == k).mean() for k in np.unique(index))


def scores(truth, chance):
    chance = chance.astype(float) / chance.sum(1, keepdims=True, dtype=float)
    guess = chance.argmax(1)
    known = list(range(len(LABELS)))
    precision, recall, f1, count = precision_recall_fscore_support(truth, guess, labels=known, zero_division=0)
    return {"macro_f1": f1_score(truth, guess, labels=known, average="macro", zero_division=0),
            "accuracy": float((guess == truth).mean()), "log_loss": log_loss(truth, chance, labels=known),
            "calibration_error": float(calibration_error(truth, chance)),
            "classes": {name: {"precision": float(precision[k]), "recall": float(recall[k]), "f1": float(f1[k]), "count": int(count[k])}
                        for k, name in enumerate(LABELS)}}


def resample(group, rng):
    names, index = np.unique(group, return_inverse=True)
    members = np.split(np.argsort(index, kind="stable"), np.cumsum(np.bincount(index))[:-1])
    return np.concatenate([members[k] for k in rng.integers(0, len(names), len(names))])


def ranges(truth, chance, group, rounds=500):
    rng = np.random.default_rng(0)
    known = list(range(len(LABELS)))
    rows = []
    for _ in range(rounds):
        pick = resample(group, rng)
        guess = chance[pick].argmax(1)
        each = f1_score(truth[pick], guess, labels=known, average=None, zero_division=0)
        rows.append(np.r_[each.mean(), each])
    low, high = np.percentile(rows, [2.5, 97.5], axis=0)
    return {name: [float(low[k]), float(high[k])] for k, name in enumerate(["macro_f1"] + LABELS)}


def gain(truth, new, old, group, rounds=2000):
    rng = np.random.default_rng(0)
    known = list(range(len(LABELS)))

    def macro(chance, pick):
        return f1_score(truth[pick], chance[pick].argmax(1), labels=known, average="macro", zero_division=0)

    picks = [resample(group, rng) for _ in range(rounds)]
    changes = np.array([macro(new, p) - macro(old, p) for p in picks])
    every = np.arange(len(truth))
    return {"gain": float(macro(new, every) - macro(old, every)), "range": np.percentile(changes, [2.5, 97.5]).tolist(),
            "chance_better": float((changes > 0).mean())}


def table(truth, chance, group):
    result, spread = scores(truth, chance), ranges(truth, chance, group)
    rows = [{"class": name, **result["classes"][name], "f1_low": spread[name][0], "f1_high": spread[name][1]} for name in LABELS]
    counts = pd.DataFrame(confusion_matrix(truth, chance.argmax(1), labels=range(len(LABELS))), index=LABELS, columns=LABELS)
    return result | {"ranges": spread}, pd.DataFrame(rows).set_index("class"), counts
