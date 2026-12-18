# Exoplanet detection

Finds periodic dips in noisy TESS 2-minute light curves and, once finished, will label each one as a planet, eclipsing binary, blend or other.

## Setup

```bash
uv sync
uv run pytest
```

## Search one star

```bash
uv run exodet search tess2019058134432-s0009-0000000036734222-0139-s_lc.fits
```

The result is printed as JSON and a plot is saved in `outputs/`. Each star ends as `signal`, `no significant signal` or `failed` with a reason.

## Status

- [x] Milestone 1: search one star end to end
- [ ] Milestone 2: labelled dataset
