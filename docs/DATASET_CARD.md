# Dataset card — Mixing Plugin Decoder

Modeled after datasheets-for-datasets / VoxEffects-style protocol docs.

## Motivation

Recover mixer/plugin **parameters** for a chosen effect chain from dry→target audio pairs. We do **not** ship commercial stems; synthetic Pedalboard renders are the default offline path.

## Sources

| Source | Role | License | How obtained |
|--------|------|---------|--------------|
| Synthetic clips (`make_synthetic_clip`) | Unit tests, smoke, regressor bootstrap | Generated in-repo | `scripts/render_data.py`, `train_regressor.py` |
| Free dry seeds (optional downloads) | Seed material for synthetic wet pairs | Per-URL terms | `scripts/download_assets.py` companions / local generate |
| **MUSDB18-HQ** (optional) | Full-song research | Research license — read before use | `download_assets.py --with-musdb` → [sigsep MUSDB](https://sigsep.github.io/datasets/musdb.html) |

Nothing under `data/` or `checkpoints/` is committed.

## Labels / targets

- Continuous native plugin parameters, also stored normalized to \([0,1]\) per `PluginChain.normalize`.
- Chain composition is **user-selected** (ST-ITO assumption), not inferred as a classification label.

## Splits

- **Song-based only** (`song_based_split`): no `song_id` appears in both train and test.
- Plain `sklearn.model_selection.train_test_split` on rows is forbidden (enforced in code + docs).
- Fixed smoke protocol: `protocols/synthetic_smoke.csv`.

## Quality checks

`run_data_quality_checks` on manifests: duplicates, missing values, dtypes, parameter-range imbalance. Warnings land in `*.quality.json`.

## Recommended reproduction sizes

| Path | Approx size | Command |
|------|-------------|---------|
| Synthetic only | MB-scale | `mise run quick` / `accuracy-check` |
| AFx-Rep checkpoint | ~1.16 GiB | `mise run download-smoke` |
| MUSDB18-HQ | ~22.7 GB | opt-in `--with-musdb` (≤30 GB gate) |

## Limitations

- Synthetic clips understate long-tail FX (reverb/delay time constants).
- Mel-stats embeddings are a fallback when AFx-Rep is unavailable.
- Licensed Waves/FabFilter material is local-only via `.env`.
