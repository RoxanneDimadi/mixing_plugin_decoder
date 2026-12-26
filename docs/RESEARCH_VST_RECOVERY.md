# Research note: connecting VSTs and recovering settings from songs

## Problem statement

Given a dry song recording and a processed target (or a commercial mix as reference), estimate the **control values** of a chosen mixer/plugin chain so a re-render matches the target as closely as possible.

This repository’s product framing is: **WAV + selected plugins → estimated settings**.

## What works today (literature + this scaffold)

**ST-ITO** treats the plugin chain as a black box:

1. Embed dry/target audio with an effects-aware encoder (**AFx-Rep**).
2. Propose parameter vectors in a normalized \([0,1]^d\) box.
3. Render through **Pedalboard-loaded VST3** (or built-ins).
4. Score by embedding similarity; optimize with **CMA-ES** (compare Optuna TPE / random search).

This recovers many continuous controls well (drive, EQ gains, reverb size, delay mix, …) and struggles when parameters are inaudible, discrete, highly coupled, or when the wrong chain is assumed.

## What does *not* work from WAV alone

- **Blind plugin recognition** (“this mix used Waves CLA-2A then FabFilter Pro-Q”) is a different task. ST-ITO **requires the user to pick the chain**.
- Proprietary plugin state blobs / session files are not reverse-engineered here.
- Licensed Waves/FabFilter binaries must be installed locally; CI cannot assume them.

## Connecting a DAW VST UI to the research stack

| Layer | Responsibility |
|-------|----------------|
| JUCE VST3 UI | File pickers, chain preset, optimizer budget, results table |
| `native/core` | Parameter model, normalization, JSON protocol, env path resolution |
| `scripts/estimate_from_request.py` | Spawn ST-ITO estimators in Python |
| Python package | Render, embed, ITO, regressor, RQ metrics |

## Data you must download for serious runs

See [DATA_DOWNLOADS.md](DATA_DOWNLOADS.md): MUSDB18-HQ, AFx-Rep (+ optional CLAP), and licensed Waves/FabFilter VST3 paths in `.env`.

## Evaluation hygiene

- Song-based splits only.
- Data-quality checks (duplicates, missing, dtypes, range imbalance).
- Report random-search baselines before trusting accuracy.
- Exclude non-identifiable parameters from failure counts.
- Fixed protocols under `protocols/` + `scripts/check_reproducibility.py`.
- Peer references: [ST-ITO](https://github.com/csteinmetz1/st-ito), [DeepAFx-ST](https://github.com/adobe-research/DeepAFx-ST), [VoxEffects](https://github.com/nii-yamagishilab/VoxEffects), [pedalboard](https://github.com/spotify/pedalboard).

## Pipeline steps (and gaps)

| Step | Status | Peer analogue |
|------|--------|---------------|
| Dry/target optim CLI | `scripts/run_optim.py` | st-ito `run_optim.py` |
| Dataset card | `docs/DATASET_CARD.md` | datasheets / VoxEffects README |
| Model card | `docs/MODEL_CARD.md` | ML model cards |
| Reproducibility checker | `scripts/check_reproducibility.py` | VoxEffects |
| Accuracy vs baseline gate | `scripts/accuracy_check.py` | ML baseline gates |
| Fixed protocols | `protocols/*.csv` | VoxEffects `protocols/` |
| AFx-Rep real forward | vendored Cnn14 + `afx_rep.pt` / `config.yaml` | st-ito `load_param_model` |
| Full MUSDB RQ tables | placeholders | DeepAFx-ST / ST-ITO eval |
| Listening audio renders | protocol only | MUSHRA packs |
