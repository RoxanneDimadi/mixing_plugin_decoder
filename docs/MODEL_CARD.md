# Model card — Mixing Plugin Decoder

## Summary

Research systems that estimate audio plugin / mixer parameters so a chosen chain reproduces a target mix from a dry song WAV. Product output: **per-parameter estimated settings** alongside ground truth when available.

Primary method under study: **ST-ITO** inference-time optimization (Steinmetz et al., 2024) with CMA-ES and Optuna TPE, plus a direct embedding→parameter regressor and a random-search baseline.

## Intended use

- Research on parameter recovery for pedalboard effects and licensed third-party VST3 (prefer **Waves**, then **FabFilter**).
- Offline lab experiments with MUSDB18-HQ or equivalent stems/mixes.
- Not a consumer DAW replacement; not for removing DRM or bypassing plugin licensing.

## Out of scope

- Guaranteeing unique identification of inaudible or highly degenerate parameters.
- Shipping vendor plugin binaries or credentials.
- Training on copyrighted commercial catalogs without appropriate licenses.

## Architecture

| Component | Description |
|-----------|-------------|
| Plugin chain | Ordered list of pedalboard built-ins or VST3 instances from `.env` paths |
| Pair features | 286 measurements of what changed between dry and target (`embeddings/paired.py`); the regressor's input |
| Embeddings | mel-stats, AFx-Rep or CLAP; used when the target is a different performance, and to propose effects |
| ITO | Black-box search minimizing the spectral difference between re-render and target |
| Regressor | MLP mapping pair features to settings, stopped on validation sources |
| Effect detector | Network over 632 pair measurements (`embeddings/strip_features.py`) that says which of 13 effects are on and where their knobs are; a search then tries doubtful effects on and off and fits missed EQ (`estimators/strip.py`) |
| Warm-start | Regressor prediction seeds CMA-ES / Optuna / random (product default) |
| Evaluation | RQ1 MAE + bootstrap CI; RQ2 MR-STFT / embedding / loudness; RQ3 listening protocol |
| Protocols | `protocols/synthetic_smoke.csv` fixed offline lists |

## Training command (regressor baseline)

```bash
uv run python scripts/download_assets.py --ensure-regressor --force
# writes checkpoints/regressor.pt (+ .meta.json)
# config: configs/regressor.yaml
# Real recordings: run scripts/fetch_real_audio.py first, or add your own stems.
# Without any, it trains on synthetic music only.
```

## Accuracy gate

```bash
uv run python scripts/accuracy_check.py --force-train
```

See `docs/RESULTS.md` for the latest gate numbers. Product path = **CMA-ES + regressor warm-start**.

## Data

- **Training / eval render:** dry stereo clips processed with randomly drawn, audible settings, which are the labels.
- **Split rule:** by source (song, drummer, composition or instrument), before rendering.
- **Quality:** duplicates, missing values, dtypes, range imbalance checked before trusting metrics.

## Metrics

- Normalized MAE in \([0,1]\) per parameter, always beside the error of answering the training median. Only `freeze_mode` is excluded.
- Audio: multi-resolution STFT loss, embedding L2, loudness difference.
- Listening: human scores per protocol in `docs/RESULTS.md`.

## Ethical / legal considerations

- Respect MUSDB and plugin vendor licenses.
- Do not redistribute stems, checkpoints, or VST3 binaries via this repository.
- Local paths and secrets stay in uncommitted `.env`.

## Environment variables (names only)

| Variable | Purpose |
|----------|---------|
| `WAVES_VST3_PATH` | Absolute path to Waves VST3 (preferred third-party) |
| `FABFILTER_VST3_PATH` | Absolute path to FabFilter VST3 |
| `MPD_DATA_ROOT` | Dataset root override |
| `MPD_CHECKPOINT_ROOT` | Checkpoint root override |
| `MPD_SAMPLE_RATE` | Default sample rate |

## Limitations

- AFx-Rep loads the Hugging Face Lightning encoder weights into a vendored Cnn14 (`embeddings/afx_cnn14.py`). Requires `checkpoints/afx_rep.pt` plus `checkpoints/config.yaml` (both from `download_assets.py --smoke`). Without them, FX-cue mel-stats is used.
- A local `regressor.pt` (compressor+reverb pedalboard) can be trained via `mise run ensure-regressor` for fast direct estimates.
- An empty chain runs the effect detector. Without `checkpoints/detector.pt`, or when the target is not the dry file processed, it falls back to ranking single effects, which handles combinations poorly.
- The detector assumes one signal order (filters and EQ, compressor, drive, modulation, delay, reverb) and at most one of each effect.
- VST3 loading is host/OS dependent and unavailable in typical CI.
- Compressor settings are recovered less well than reverb settings, and ratio on unfamiliar instruments is not reliably recovered (see `docs/RESULTS.md`).
- Tested only on targets rendered with the same plugins, never on finished commercial mixes.

## Citation

Steinmetz et al., ST-ITO (2024). See paper for AFx-Rep and ITO details. This repository is an independent research scaffold, not an official release of that work.
