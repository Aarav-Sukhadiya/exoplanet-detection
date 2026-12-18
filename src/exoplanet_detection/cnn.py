import copy

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .baseline import feature_names, targets, weights
from .dataset import LABELS
from .features import GLOBAL_BINS, LOCAL_BINS

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class Scaler:
    def __init__(self, values):
        self.low, self.middle, self.high = np.nanpercentile(values, [10, 50, 90], axis=0)

    def __call__(self, values):
        scaled = (values - self.middle) / np.maximum(self.high - self.low, 1e-6)
        missing = ~np.isfinite(scaled)
        return np.hstack([np.arcsinh(np.where(missing, 0, scaled)), missing]).astype(np.float32)


def pictures(level, filled, depth):
    size = np.maximum(depth, 1e-6)[:, None]
    level = np.clip(level / size, -3, 2).astype(np.float32)
    return np.stack([level, filled.astype(np.float32)], 1)


def block(a, b):
    return nn.Sequential(nn.Conv1d(a, b, 5, padding=2), nn.BatchNorm1d(b), nn.ReLU(),
                         nn.Conv1d(b, b, 5, padding=2), nn.BatchNorm1d(b), nn.ReLU(), nn.MaxPool1d(2))


class Net(nn.Module):
    def __init__(self, facts, width=16, drop=0.4):
        super().__init__()
        self.wide = nn.Sequential(block(2, width), block(width, 2 * width), block(2 * width, 2 * width), nn.AdaptiveMaxPool1d(4), nn.Flatten())
        self.near = nn.Sequential(block(8, 2 * width), block(2 * width, 2 * width), nn.AdaptiveAvgPool1d(6), nn.Flatten())
        self.facts = nn.Sequential(nn.Linear(facts, 64), nn.ReLU(), nn.Dropout(drop), nn.Linear(64, 32), nn.ReLU())
        self.last = nn.Sequential(nn.Dropout(drop), nn.Linear(8 * width + 12 * width + 32, 64), nn.ReLU(), nn.Dropout(drop), nn.Linear(64, len(LABELS)))

    def forward(self, image, facts):
        wide, near = image[:, :, :GLOBAL_BINS], image[:, :, GLOBAL_BINS:]
        near = near.reshape(len(image), 8, LOCAL_BINS)
        return self.last(torch.cat([self.wide(wide), self.near(near), self.facts(facts)], 1))


def jitter(image, facts):
    image = image.clone()
    edges = [0, GLOBAL_BINS] + [GLOBAL_BINS + LOCAL_BINS * k for k in range(1, 5)]
    flip = torch.rand(len(image), device=image.device) < 0.5
    for start, stop in zip(edges[:-1], edges[1:]):
        part = image[:, :, start:stop]
        image[:, :, start:stop] = torch.where(flip[:, None, None], part.flip(2), part)
    noise = torch.randn_like(image[:, 0]) * 0.08 * torch.rand(len(image), 1, device=image.device)
    image[:, 0] += noise
    hide = torch.rand_like(facts) < 0.05
    return image, facts.masked_fill(hide, 0)


def fit(train, rest, seed, epochs=120, patience=20, batch=128):
    torch.manual_seed(seed)
    images, facts, truth, weight = (torch.as_tensor(x, device=DEVICE) for x in train)
    held_images, held_facts, held_truth, held_weight = (torch.as_tensor(x, device=DEVICE) for x in rest)
    net = Net(facts.shape[1]).to(DEVICE)
    best_at = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=0.02)
    plan = torch.optim.lr_scheduler.OneCycleLR(best_at, 2e-3, total_steps=epochs * (len(truth) // batch + 1))
    best, best_loss, waited = None, np.inf, 0
    for _ in range(epochs):
        net.train()
        for pick in torch.randperm(len(truth), device=DEVICE).split(batch):
            if len(pick) > 1:
                image, fact = jitter(images[pick], facts[pick])
                loss = (F.cross_entropy(net(image, fact), truth[pick], reduction="none", label_smoothing=0.03) * weight[pick]).mean()
                best_at.zero_grad()
                loss.backward()
                best_at.step()
            plan.step()
        net.eval()
        with torch.no_grad():
            loss = (F.cross_entropy(net(held_images, held_facts), held_truth, reduction="none") * held_weight).sum() / held_weight.sum()
        waited += 1
        if loss.item() < best_loss:
            best, best_loss, waited = copy.deepcopy(net.state_dict()), loss.item(), 0
        if waited >= patience:
            break
    net.load_state_dict(best)
    return net.eval(), best_loss


def pack(examples, level, filled, scaler, names):
    values = examples[names].to_numpy(float)
    return (pictures(level, filled, examples["depth"].to_numpy()), scaler(values), targets(examples), weights(examples).astype(np.float32))


def chances(net, packed):
    with torch.no_grad():
        return torch.softmax(net(torch.as_tensor(packed[0], device=DEVICE), torch.as_tensor(packed[1], device=DEVICE)), 1).cpu().numpy()
