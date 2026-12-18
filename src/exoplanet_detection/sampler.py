import emcee
import numpy as np
import torch
from transitleastsquares.transit_model import NODES_OCCULTATION, _cosine_nodes

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
WALKERS = 48
FAR_NODES = 8


def disk(z, ratio, u1, u2, nodes):
    s, w = (torch.as_tensor(np.asarray(v).ravel(), dtype=z.dtype, device=z.device) for v in _cosine_nodes(nodes))
    blocked = torch.zeros_like(z)

    def light(r):
        m = 1 - torch.sqrt(torch.clamp(1 - r * r, min=0))
        return (1 - u1[..., None] * m - u2[..., None] * m * m) * r

    covered = torch.clamp(ratio - z, 0, 1)
    blocked = 2 * np.pi * torch.sum(w * light(covered[..., None] * s), -1) * covered
    low, high = torch.abs(z - ratio), torch.clamp(z + ratio, max=1)
    width = torch.clamp(high - low, min=0)
    r = low[..., None] + width[..., None] * s
    top = r * r + z[..., None] ** 2 - ratio[..., None] ** 2
    angle = torch.arccos(torch.clamp(top / torch.clamp(2 * r * z[..., None], min=1e-12), -1, 1))
    blocked = blocked + torch.sum(w * light(r) * 2 * angle, -1) * width
    return blocked / (np.pi * (1 - u1 / 3 - u2 / 6))


class Batch:
    def __init__(self, problems):
        parts = []
        for p in problems:
            d = p.data
            x = (d["time"] - p.t0 + p.period / 2) % p.period - p.period / 2
            near = np.abs(x) < 0.9 * p.duration
            parts.append([(d["time"][k] - p.t0, 1 - d["flux"][k], 1 / d["error"][k]) for k in (near, ~near)])
        self.near, self.far = (self.pad([q[k] for q in parts]) for k in (0, 1))

        def column(values, kind=torch.float64):
            return torch.as_tensor(np.array(values), dtype=kind, device=DEVICE)

        self.width = column([p.data["width"] for p in problems])
        self.t0 = column([p.t0 for p in problems])
        self.low, self.high = column([p.low for p in problems]), column([p.high for p in problems])
        self.middle = column([[np.log(p.star["rho"]), *p.dark] for p in problems])
        self.spread = column([[p.star["log_rho_error"], 0.1, 0.1] for p in problems])

    @staticmethod
    def pad(rows):
        longest = max(max(len(r[0]) for r in rows), 1)
        out = np.zeros((3, len(rows), longest))
        for k, row in enumerate(rows):
            out[:, k, : len(row[0])] = row
        return [torch.as_tensor(v, device=DEVICE) for v in out]

    def misfit(self, x, points, where, shifts, nodes):
        time, lost, weight = (v[where][:, None, :] for v in points)
        t0, period = (x[..., 0] - self.t0[where][:, None])[..., None], x[..., 1:2]
        ratio, impact = torch.exp(x[..., 2:3]), x[..., 3:4]
        scaled = 4.2069 * (torch.exp(x[..., 4:5]) * period**2) ** (1 / 3)
        small = [v.float() for v in (ratio, x[..., 5:6], x[..., 6:7])]
        blocked = 0
        for shift in shifts:
            angle = 2 * np.pi * (time + shift * self.width[where][:, None, None] - t0) / period
            depth = impact * torch.cos(angle)
            z = torch.sqrt((scaled * torch.sin(angle)) ** 2 + depth**2)
            z = torch.where(torch.cos(angle) > 0, z, 9.0).float()
            blocked = blocked + disk(z, *(v.expand_as(z) for v in small), nodes) / len(shifts)
        level = x[..., 7:8]
        return ((((1 - level) + level * blocked.double() - lost) * weight) ** 2).sum(-1)

    def chance(self, x, where):
        ratio = torch.exp(x[..., 2])
        scaled = 4.2069 * (torch.exp(x[..., 4]) * x[..., 1] ** 2) ** (1 / 3)
        bad = ((x < self.low[where][:, None]) | (x > self.high[where][:, None])).any(-1)
        bad |= (x[..., 3] > 1 + ratio) | (x[..., 5] + x[..., 6] > 1) | (scaled < 1 + ratio)
        safe = torch.where(bad[..., None], x[:, :1].expand_as(x), x)
        total = self.misfit(safe, self.near, where, (-1 / 3, 0, 1 / 3), NODES_OCCULTATION)
        total = total + self.misfit(safe, self.far, where, (0,), FAR_NODES)
        total = total + (((x[..., 4:7] - self.middle[where][:, None]) / self.spread[where][:, None]) ** 2).sum(-1)
        return torch.where(bad | ~torch.isfinite(total), -torch.inf, -0.5 * total)


def first_walkers(problem, best, rng):
    start = best.copy()
    spread = np.array([problem.duration / 100, problem.period * 1e-5, 0.02, 0.05, 0.05, 0.03, 0.03, 1e-5])
    first = []
    for _ in range(20000):
        x = start + spread * rng.normal(size=8)
        x[3] = abs(x[3])
        if np.isfinite(problem.chance(x)):
            first.append(x)
        if len(first) == WALKERS:
            return np.array(first)
    return None


def step(batch, x, score, where, draw):
    stars, walkers, size = x.shape
    half = walkers // 2
    order = torch.argsort(torch.rand(stars, walkers, device=DEVICE, generator=draw), 1)
    x, score = torch.take_along_dim(x, order[..., None], 1), torch.take_along_dim(score, order, 1)
    stretch = torch.rand(1, device=DEVICE, generator=draw).item() < 0.25
    for side in (0, 1):
        mine, rest = slice(side * half, (side + 1) * half), slice((1 - side) * half, (2 - side) * half)
        now, others = x[:, mine], x[:, rest]
        if stretch:
            z = (torch.rand(stars, half, device=DEVICE, generator=draw, dtype=x.dtype) + 1) ** 2 / 2
            partner = torch.randint(half, (stars, half, 1), device=DEVICE, generator=draw)
            centre = torch.take_along_dim(others, partner, 1)
            new, extra = centre + z[..., None] * (now - centre), (size - 1) * torch.log(z)
        else:
            a = torch.randint(half, (stars, half, 1), device=DEVICE, generator=draw)
            b = (a + torch.randint(1, half, (stars, half, 1), device=DEVICE, generator=draw)) % half
            big = torch.rand(stars, half, 1, device=DEVICE, generator=draw) < 0.1
            scale = torch.where(big, 1.0, 2.38 / np.sqrt(2 * size))
            tiny = 1 + 1e-2 * torch.randn(stars, half, 1, device=DEVICE, generator=draw, dtype=x.dtype)
            new, extra = now + scale * tiny * (torch.take_along_dim(others, a, 1) - torch.take_along_dim(others, b, 1)), 0
        got = batch.chance(new, where)
        take = torch.log(torch.rand(stars, half, device=DEVICE, generator=draw, dtype=x.dtype)) < got - score[:, mine] + extra
        x[:, mine], score[:, mine] = torch.where(take[..., None], new, now), torch.where(take, got, score[:, mine])
    back = torch.argsort(order, 1)
    return torch.take_along_dim(x, back[..., None], 1), torch.take_along_dim(score, back, 1)


def sample_many(problems, bests, seed=0, chunk=3000, most=24000, thin=3):
    rng = np.random.default_rng(seed)
    draw = torch.Generator(DEVICE).manual_seed(seed)
    answers = [(None, False, np.nan)] * len(problems)
    first = [first_walkers(p, b, rng) for p, b in zip(problems, bests)]
    active = [k for k, f in enumerate(first) if f is not None]
    if not active:
        return answers
    batch = Batch([problems[k] for k in active])
    where = torch.arange(len(active), device=DEVICE)
    x = torch.as_tensor(np.array([first[k] for k in active]), device=DEVICE)
    score, kept = batch.chance(x, where), {k: [] for k in active}
    with torch.no_grad():
        for done in range(chunk, most + 1, chunk):
            saved = []
            for k in range(chunk):
                x, score = step(batch, x, score, where, draw)
                if k % thin == 0:
                    saved.append(x.clone())
            saved = torch.stack(saved, 1).cpu().numpy()
            stay = []
            for row, name in enumerate(where.tolist()):
                star = active[name]
                kept[star].append(saved[row])
                chain = np.concatenate(kept[star])
                used = chain[len(chain) // 3:]
                lag = float(np.max(emcee.autocorr.integrated_time(used, tol=0, quiet=True)))
                ready = np.isfinite(lag) and len(used) > 50 * lag
                if ready or done + chunk > most:
                    answers[star] = (used.reshape(-1, 8), bool(ready), lag * thin)
                    kept[star] = []
                else:
                    stay.append(row)
            if not stay:
                break
            x, score, where = x[stay], score[stay], where[stay]
    return answers
