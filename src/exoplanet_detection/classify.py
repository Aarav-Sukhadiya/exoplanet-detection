import json

import numpy as np
import pandas as pd
import torch
import xgboost as xgb

from . import cnn
from .baseline import MODELS, load_model
from .clean import Rejected
from .dataset import LABELS
from .features import measure
from .search import search
from .train import blend, soften

SURE = 0.6


class Classifier:
    def __init__(self, folder=MODELS):
        self.plan = json.loads((folder / "plan.json").read_text())
        self.tree = load_model()
        saved = torch.load(folder / "network.pt", map_location=cnn.DEVICE, weights_only=False)
        self.scaler = cnn.Scaler.__new__(cnn.Scaler)
        self.scaler.low, self.scaler.middle, self.scaler.high = saved["low"], saved["middle"], saved["high"]
        self.nets = []
        for state in saved["nets"]:
            net = cnn.Net(2 * len(self.plan["features"])).to(cnn.DEVICE)
            net.load_state_dict(state)
            self.nets.append(net.eval())

    def both(self, rows, level, filled):
        values = rows.reindex(columns=self.plan["features"]).to_numpy(float)
        tree = self.tree.predict(xgb.DMatrix(values, feature_names=self.plan["features"]))
        image = torch.as_tensor(cnn.pictures(level, filled, rows["depth"].to_numpy()), device=cnn.DEVICE)
        facts = torch.as_tensor(self.scaler(values), device=cnn.DEVICE)
        with torch.no_grad():
            net = np.mean([torch.softmax(n(image, facts), 1).cpu().numpy() for n in self.nets], axis=0)
        return tree, net

    def chances(self, rows, level, filled):
        tree, net = self.both(rows, level, filled)
        return soften(blend(tree, net, self.plan["network_weight"]), self.plan["heat"]), tree, net

    def star(self, curve, threads=4):
        head = {"tic": curve.tic, "sector": curve.sector}
        try:
            found, _ = search(curve, threads=threads)
        except Rejected as e:
            return head | {"state": "failed", "reason": str(e), "signals": []}
        if not found:
            return head | {"state": "no significant signal", "signals": []}
        measured = [measure(curve, found, k) for k in range(len(found))]
        rows = pd.DataFrame([m[0] | {"depth": s.depth} for m, s in zip(measured, found)])
        final, tree, net = self.chances(rows, np.array([m[1][0] for m in measured]), np.array([m[1][1] for m in measured]))
        signals = []
        for k, s in enumerate(found):
            agree = tree[k].argmax() == net[k].argmax() or self.plan["network_weight"] in (0, 1)
            sure = final[k].max() >= SURE and agree
            signals.append(s.as_dict() | {"label": LABELS[final[k].argmax()] if sure else "uncertain",
                                          "best_guess": LABELS[final[k].argmax()],
                                          "chances": {n: round(float(c), 3) for n, c in zip(LABELS, final[k])}})
        return head | {"state": "signal", "signals": signals}
