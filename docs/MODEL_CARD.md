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
| Embeddings | AFx-Rep (primary, checkpoint optional), CLAP (optional), mel-stats (always-on baseline) |
| ITO | Black-box search minimizing embedding distance between re-render and target |
| Regressor | Small MLP / ridge mapping concatenated dry/target features to normalized params |
| Warm-start | Regressor prediction seeds CMA-ES / Optuna / random (product default) |
| Evaluation | RQ1 MAE + bootstrap CI; RQ2 MR-STFT / embedding / loudness; RQ3 listening protocol |
| Protocols | `protocols/synthetic_smoke.csv` fixed offline lists |

## Training command (regressor baseline)

```bash
uv run python scripts/download_assets.py --ensure-regressor --force
# writes checkpoints/regressor.pt (+ .meta.json)
# config: configs/regressor.yaml (song-based split, mel_stats, seed=0)
```

## Offline accuracy gate (synthetic)

```bash
uv run python scripts/accuracy_check.py --force-train
```

See `docs/RESULTS.md` for the latest gate numbers. Product path = **CMA-ES + regressor warm-start**.

## Data

- **Training / eval render:** dry clips processed with randomly sampled parameters; true params logged.
- **Split rule:** by `song_id` only (no random row split).
- **Quality:** duplicates, missing values, dtypes, range imbalance checked before trusting metrics.

## Metrics

- Normalized MAE in \([0,1]\) per parameter; non-identifiable params excluded from failure tallies.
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
- Empty chains can auto-propose likely pedalboard effects (`--propose-effects` / empty session chain).
- VST3 loading is host/OS dependent and unavailable in typical CI.
- Short synthetic clips understate parameters that need long tails (reverb/delay).

## Citation

Steinmetz et al., ST-ITO (2024). See paper for AFx-Rep and ITO details. This repository is an independent research scaffold, not an official release of that work.
