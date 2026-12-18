# Exoplanet detection

Finds repeating dips in noisy TESS 2-minute light curves and labels each one as a planet, eclipsing binary (EB), blend or other, or as uncertain.

## Setup

```bash
uv sync
uv run pytest
```

## Use

```bash
uv run exodet search <file>      # find dips, save a plot in outputs/
uv run exodet classify <file>    # find dips and label them (needs trained models)
uv run exodet fit <file>         # also measure planet candidates: size, period, duration, temperature
```

`<file>` is a FITS path or a MAST file name such as `tess2019058134432-s0009-0000000036734222-0139-s_lc.fits`. Each star ends as `signal`, `no significant signal` or `failed` with a reason.

`classify` and `fit` need the trained models, which are attached to the [v0.1.0 release](https://github.com/Aarav-Sukhadiya/exoplanet-detection/releases/tag/v0.1.0):

```bash
mkdir -p models
cd models
for f in baseline.json network.pt plan.json; do
  curl -LO https://github.com/Aarav-Sukhadiya/exoplanet-detection/releases/download/v0.1.0/$f
done
```

Light curves are downloaded when you give a MAST file name.

## Rebuild everything

`dataset build` reads the catalogue tables in `data/catalogs` and the sector lists in `data/sectors`.

```bash
uv run exodet dataset build --stars 800
uv run exodet dataset download
uv run exodet examples
uv run exodet threshold
uv run exodet inject
uv run exodet train
```

## Validation results

2,313 stars. Scores are for signals the search found, on 312 signals from validation stars. The test stars have not been scored yet.

| Model | Macro F1 | Log loss | Planet F1 | EB F1 | Blend F1 | Other F1 |
|---|---|---|---|---|---|---|
| XGBoost | 0.849 | 0.371 | 0.890 | 0.846 | 0.714 | 0.944 |
| Network | 0.830 | 0.376 | 0.851 | 0.834 | 0.710 | 0.924 |
| Combined | 0.858 | 0.344 | 0.889 | 0.865 | 0.725 | 0.955 |

- The combined model's F1 gain over XGBoost is 0.009 (95% range -0.003 to 0.026), so it is not a proven improvement.
- The search recovers 82% of planets, 89% of EBs and 80% of blends at the right period (training and validation stars). Missed stars are not in the table above.
- 11% of upside-down quiet stars still give a signal.
- The classes are roughly balanced here. Real planets are much rarer, so precision on a random star will be lower.

## Status

- [x] Milestone 1: search one star end to end
- [x] Milestone 2: labelled dataset
- [x] Milestone 3: blends (real ones, plus fake ones for training)
- [x] Milestone 4: cleaning and search
- [x] Milestone 5: features and XGBoost baseline
- [x] Milestone 6: network and combined model
- [ ] Milestone 7: planet parameters with uncertainties (works; 1 sigma error bars are still slightly too small)
- [ ] Milestone 8: full sector
- [ ] Milestone 9: dashboard, report and the one-time test score

## Licence

MIT
