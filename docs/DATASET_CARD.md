# Dataset card — Mixing Plugin Decoder

Modeled after datasheets-for-datasets / VoxEffects-style protocol docs.

## Motivation

Recover mixer/plugin **parameters** for a chosen effect chain from dry→target audio pairs. We do **not** ship commercial stems; effects are rendered with Pedalboard onto dry audio.

## Sources

| Source | Role | License | How obtained |
|--------|------|---------|--------------|
| Synthetic music (`make_music_clip`) | Part of training; all of it when there are no recordings | Generated in-repo | `train_regressor.py`, `render_data.py` |
| Test tones (`make_synthetic_clip`) | Unit tests only | Generated in-repo | |
| Groove drums, 9 drummers | Training and test | CC BY 4.0 | `scripts/fetch_real_audio.py` |
| NSynth notes, assembled into phrases, 53 instruments (16 kHz) | Training and test | CC BY 4.0 | `scripts/fetch_real_audio.py` |
| GuitarSet, 6 guitarists | Training and test | CC BY 4.0 | `scripts/fetch_real_audio.py` |
| VocalSet, 20 singers | Training and test | CC BY 4.0 | `scripts/fetch_real_audio.py` |
| MAESTRO piano, 60 compositions | Test only | CC BY-NC-SA 4.0 | `scripts/fetch_real_audio.py` |
| Your own dry stems | Training and test | yours | `data/real_audio/<family>/<song>/*.wav` |
| Free dry seeds (optional downloads) | Seed material for synthetic wet pairs | Per-URL terms | `scripts/download_assets.py` companions / local generate |
| **MUSDB18-HQ** (optional) | Full-song research | Research license — read before use | `download_assets.py --with-musdb` → [sigsep MUSDB](https://sigsep.github.io/datasets/musdb.html) |

Nothing under `data/` or `checkpoints/` is committed.

## Labels / targets

- Continuous native plugin parameters, also stored normalized to \([0,1]\) per `PluginChain.normalize`.
- Chain composition: chosen by the user, or found by the effect detector, whose training examples label each of 13 effects as on or off (`data/strip.py`). An effect nobody could hear is labelled off.

## Splits

- **By source** (`split_groups`): a song, drummer, composition or instrument is in one split only, decided before rendering.
- Manifests use `song_based_split`: no `song_id` appears in both train and test.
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

- Only 9 drummers, so drum results rest on few independent sources.
- Only 6 guitarists, two of them in the test set.
- VocalSet is unaccompanied, trained singing: scales, arpeggios and short excerpts.
- NSynth has nothing above 8 kHz.
- Mel-stats embeddings are a fallback when AFx-Rep is unavailable.
- Licensed Waves/FabFilter material is local-only via `.env`.
