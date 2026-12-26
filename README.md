# Mixing Plugin Decoder

**Product goal:** give the system a song WAV plus a selected plugin chain, and get back estimated mixer / plugin settings that recreate the processed sound as closely as possible.

**Windows VST3 / Standalone:** download CI artifacts or build locally — see **[docs/INSTALL_WINDOWS.md](docs/INSTALL_WINDOWS.md)** (Actions artifact names, VST3 install path, DAW rescan, troubleshooting).

**Fresh machine setup:** see **[docs/SETUP.md](docs/SETUP.md)** (Windows PowerShell / Git Bash, macOS, Linux), including how to create a local `.env` with Waves and FabFilter VST3 paths.

## What this repo is

Research scaffold for **parameter recovery** on ordered audio plugin chains (ST-ITO style: Steinmetz et al., 2024). Methodologically we still:

1. Render dry→wet pairs with known parameters (song-based splits; never plain random row splits).
2. Embed audio (AFx-Rep primary when checkpoints exist; CLAP / mel-stat baselines).
3. Compare estimators: inference-time optimization (CMA-ES vs Optuna TPE), a direct regressor, and random search with the same budget.
4. Report RQ1 (parameter MAE), RQ2 (re-render audio closeness), RQ3 (listening protocol).

Third-party plugins for the product path prefer **Waves**, then **FabFilter**, loaded from paths in an uncommitted `.env`. **Pedalboard built-ins** are used for unit tests and `mise run quick`.

## Quick start (dev)

```bash
uv sync --all-extras
uv run ruff check .
uv run pytest
mise run quick        # synthetic ITO with pedalboard
mise run e2e-smoke    # sync + tests + estimation + UI bridge dry-run
mise run download-inventory   # print checkpoint/dataset sizes (no download)
uv run python scripts/fetch_real_audio.py  # training recordings (3.7 GB of downloads)
uv run python scripts/train_detector.py    # checkpoints/detector.pt, finds the effects (about 30 min)
mise run ensure-regressor     # train/save checkpoints/regressor.pt (about 10 min)
mise run native-test  # Catch2 suite under native/core (no JUCE)
# Plugin (needs network once for JUCE 8.0.6 FetchContent):
#   cmake -S native/plugin -B native/plugin/build -DMPD_FETCH_JUCE=ON
#   cmake --build native/plugin/build --config Release
```

CLI shortcuts (same scripts): `mpd download --ensure-regressor`, `mpd estimate --request-json ...`, `mpd e2e-smoke`.

```bash
mise run repro-check
mise run accuracy-check
uv run python scripts/run_optim.py dry.wav --target wet.wav --budget 64
```

Peer-aligned docs: [DATASET_CARD.md](docs/DATASET_CARD.md), [REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md), [RESULTS.md](docs/RESULTS.md). References: [ST-ITO](https://github.com/csteinmetz1/st-ito), [DeepAFx-ST](https://github.com/adobe-research/DeepAFx-ST), [VoxEffects](https://github.com/nii-yamagishilab/VoxEffects), [pedalboard](https://github.com/spotify/pedalboard).

Smoke stays under ~4 GB of optional checkpoints (or 0 with mel-stats fallback). Full MUSDB18-HQ (~22.7 GB) is optional — see [docs/DATA_DOWNLOADS.md](docs/DATA_DOWNLOADS.md). Setup: [docs/SETUP.md](docs/SETUP.md). Windows binaries: [docs/INSTALL_WINDOWS.md](docs/INSTALL_WINDOWS.md).

## Local `.env` (never commit)

Create `.env` by hand (there is no `.env.example`). Exact variable names:

```bash
WAVES_VST3_PATH=/absolute/path/to/Plugin.vst3
FABFILTER_VST3_PATH=/absolute/path/to/FabFilter.vst3
MPD_DATA_ROOT=data
MPD_CHECKPOINT_ROOT=checkpoints
MPD_SAMPLE_RATE=44100
```

## Layout

| Path | Role |
|------|------|
| `src/mixing_plugin_decoder/` | Package: data, embeddings, ITO, regressor, evaluation |
| `native/core/` | C++17 estimator protocol + Catch2 tests |
| `native/plugin/` | JUCE VST3 + Standalone UI (thin host) |
| `configs/*.yaml` | Pipeline and plugin-chain configs |
| `scripts/` | Stage entrypoints (`render_data`, `embed`, `estimate_ito`, …) |
| `docs/INSTALL_WINDOWS.md` | Windows CI artifacts + VST3 install |
| `docs/SETUP.md` | Cross-OS setup |
| `docs/VST_UI.md` | Plugin architecture / threading |
| `docs/RESULTS.md` | RQ tables (placeholders until full runs) |
| `docs/MODEL_CARD.md` | Model card |
| `tests/` | Synthetic-audio unit tests (no external data) |

## Findings (placeholder)

Full experiment tables live in [docs/RESULTS.md](docs/RESULTS.md). Until MUSDB + checkpoints + licensed VST3s are available, only synthetic / pedalboard quick runs are expected to pass offline.

## License

MIT — see [LICENSE](LICENSE).
