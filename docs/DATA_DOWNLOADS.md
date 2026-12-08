# What data / binaries need to be downloaded

Nothing in this list is committed to git (audio, weights, VST binaries, and `.env` stay local).

**Size gate:** any planned download set over **30 GB** must be approved before downloading. Prefer the under-30 GB smoke path below.

Inventory (no downloads):

```bash
uv run python scripts/download_assets.py --inventory
# or: mise run download-inventory
```

## Size inventory (approximate)

| Asset | Group | Approx size | Script key | Destination |
|-------|-------|-------------|------------|-------------|
| **AFx-Rep** (`afx-rep.ckpt`) | smoke | **~1.16 GiB** | `afx_rep` | `checkpoints/afx_rep.pt` |
| **Parameter regressor** | smoke (local train) | **~2 MiB** | `regressor` | `checkpoints/regressor.pt` |
| **LAION-CLAP** music ckpt | optional checkpoint | **~2.35 GiB** | `clap` | `checkpoints/clap.pt` |
| BEATs companion | optional checkpoint | ~361 MiB | `beats` | `checkpoints/BEATs_iter3_plus_AS2M.pt` |
| FXencoder_ps companion | optional checkpoint | ~326 MiB | `fxencoder` | `checkpoints/FXencoder_ps.pt` |
| **MUSDB18-HQ** zip | optional data | **~22.7 GB** | `musdb18hq` | `data/musdb18hq.zip` |

| Planned set | Approx total | Default? |
|-------------|--------------|----------|
| Smoke checkpoints (AFx-Rep only) | **~1.16 GiB** | Yes (`--smoke`) |
| Smoke + CLAP | **~3.51 GiB** | Opt-in (`--all-smoke-checkpoints`) |
| Full research (MUSDB + AFx-Rep + CLAP) | **~26.2 GB** | Opt-in; still under 30 GB but **not** auto-downloaded |
| + companions (BEATs + FXencoder) | **~27.3 GB** | Opt-in |

Sources: [csteinmetz1/afx-rep](https://huggingface.co/csteinmetz1/afx-rep), [lukewys/laion_clap](https://huggingface.co/lukewys/laion_clap), [MUSDB18-HQ on Zenodo](https://zenodo.org/records/3338373).

## Required for unit / quick tests only

| Item | Needed? | Notes |
|------|---------|-------|
| Python deps via `uv sync` | Yes | No external datasets |
| Catch2 (CMake FetchContent) | Auto | Pulled when building `native/core` tests |
| JUCE (CMake FetchContent) | Only for VST3 UI build | Tag `8.0.6` |

You do **not** need MUSDB, checkpoints, or Waves/FabFilter to run:

```bash
uv sync --all-extras && uv run pytest && uv run python scripts/quick_test.py
# Full smoke (tests + synthetic estimation + UI bridge dry-run):
mise run e2e-smoke
cmake -S native/core -B native/core/build && cmake --build native/core/build && ctest --test-dir native/core/build --output-on-failure
```

## Smoke downloads (allowed by default)

```bash
# AFx-Rep only (~1.16 GiB) — preferred smoke checkpoint
mise run download-smoke
# or: uv run python scripts/download_assets.py --smoke

# Train/save the local pedalboard parameter regressor (no remote fetch)
mise run ensure-regressor
# or: uv run python scripts/download_assets.py --ensure-regressor
# or: mpd download --ensure-regressor

# Optional CLAP baseline (~2.35 GiB extra)
mise run download-clap
```

Weights land under `checkpoints/` (gitignored) or `$MPD_CHECKPOINT_ROOT`. Without AFx-Rep/CLAP the code falls back to **mel-spectrogram statistics** (with FX cues) so smoke / unit tests still work. The regressor is created locally and used when the UI/bridge sets `optimizer: "regressor"`.

## Optional: full MUSDB18-HQ

| Asset | Approx size | Where it goes | License / source |
|-------|-------------|----------------|------------------|
| **MUSDB18-HQ** | ~22.7 GB | `data/musdb18hq/` after unzip (or `$MPD_DATA_ROOT`) | https://sigsep.github.io/datasets/musdb.html — research license; read before download |

```bash
# Explicit opt-in (script still refuses if a selection would exceed 30 GB)
uv run python scripts/download_assets.py --with-musdb
# Then unzip into data/musdb18hq/{train,test}/...
```

### Already have MUSDB / Aalto locally?

Point `.env` at the course (or any) data root that contains `raw/musdb18hq` and/or `processed/aalto`:

```bash
MPD_DATA_ROOT=C:\path\to\...\data
```

Then render:

```bash
# Pedalboard FX on MUSDB mixtures (smoke: --limit-songs 4)
uv run python scripts/render_data.py --from-musdb --limit-songs 4 --write-audio

# Aalto dry→wet tape pairs (targets are real tape captures; no synthetic FX)
uv run python scripts/render_data.py --from-aalto --limit 32
```

`--smoke` also pulls `checkpoints/config.yaml` next to `afx_rep.pt` so the vendored Cnn14 can load AFx-Rep weights for a real forward pass.
Prefer synthetic clips (`mise run e2e-smoke` / `mise run quick`) until you need full-song experiments. Full MUSDB is **not** required for the product dry-run path.

## Optional ST-ITO companions

`--with-companions` pulls BEATs + FXencoder (~0.7 GiB) from the same Hugging Face repo. Not required for mel_stats smoke.

## Required to open this project as a VST3 in a DAW

| Asset | Notes |
|-------|-------|
| CMake ≥ 3.22, C++17 compiler | MSVC / Xcode / Clang / GCC |
| JUCE 8 (fetched by CMake) | First configure downloads the framework |
| Linux GUI/audio libs | e.g. ALSA, X11, FreeType, (often) WebKit disabled in our flags |
| Built artifact | `Mixing Plugin Decoder.vst3` under the CMake build tree; copy into your OS VST3 folder |

See [VST_UI.md](VST_UI.md) for build/install commands per OS. Windows CI artifacts: [INSTALL_WINDOWS.md](INSTALL_WINDOWS.md).

## Local `.env` (create by hand — no `.env.example`)

```bash
WAVES_VST3_PATH=/absolute/path/to/WavesPlugin.vst3
FABFILTER_VST3_PATH=/absolute/path/to/FabFilterPlugin.vst3
MPD_DATA_ROOT=data
MPD_CHECKPOINT_ROOT=checkpoints
MPD_SAMPLE_RATE=44100
MPD_REPO_ROOT=/absolute/path/to/mixing_plugin_decoder
```

`MPD_REPO_ROOT` lets an installed VST3 find `scripts/estimate_from_request.py` even when the DAW cwd is not the checkout.

**Waves** then **FabFilter** are local licensed installs only — never committed, never present in CI. Pedalboard built-ins cover dry-run / smoke.

## Important research caveat

“Recognizing which plugins were used on a song” is **not** solved by scanning the WAV alone. ST-ITO (and this UI) assume **you select the plugin chain**; the system estimates **parameter settings** for that chain so a re-render matches the target. Blind plugin identification (which vendor/effect was used) is a separate, harder problem and out of scope for the current method.

Smoke / synthetic results are **not** evidence that reverse-engineering works on real commercial mixes — treat [RESULTS.md](RESULTS.md) placeholders as unfinished until a full MUSDB + checkpoint eval is logged.
