# What data / binaries need to be downloaded

Nothing in this list is committed to git (audio, weights, VST binaries, and `.env` stay local).

## Required for unit / quick tests only

| Item | Needed? | Notes |
|------|---------|-------|
| Python deps via `uv sync` | Yes | No external datasets |
| Catch2 (CMake FetchContent) | Auto | Pulled when building `native/core` tests |
| JUCE (CMake FetchContent) | Only for VST3 UI build | Tag `8.0.6` |

You do **not** need MUSDB, checkpoints, or Waves/FabFilter to run:

```bash
uv sync --all-extras && uv run pytest && uv run python scripts/quick_test.py
cmake -S native/core -B native/core/build && cmake --build native/core/build && ctest --test-dir native/core/build --output-on-failure
```

## Required for real ST-ITO / “recognize settings on songs” experiments

| Asset | Approx size | Where it goes | License / source |
|-------|-------------|----------------|------------------|
| **MUSDB18-HQ** | tens of GB | `data/musdb18hq/` or `$MPD_DATA_ROOT` | https://sigsep.github.io/datasets/musdb.html — research license; read before download |
| **AFx-Rep checkpoint** (ST-ITO) | model weights | `checkpoints/afx_rep.pt` or `$MPD_CHECKPOINT_ROOT` | Upstream ST-ITO release: https://github.com/csteinmetz1/st-ito |
| **LAION-CLAP checkpoint** (baseline) | model weights | `checkpoints/clap.pt` | LAION-CLAP release; optional if using mel-stats only |
| **Waves VST3** (preferred product path) | vendor installer | absolute path in `.env` as `WAVES_VST3_PATH` | Commercial license from Waves |
| **FabFilter VST3** (next) | vendor installer | absolute path in `.env` as `FABFILTER_VST3_PATH` | Commercial license from FabFilter |

Optional open-source VST3s (as in the ST-ITO paper’s Linux plugin set) can be used for research before buying Waves/FabFilter; still do not commit binaries.

## Required to open this project as a VST3 in a DAW

| Asset | Notes |
|-------|-------|
| CMake ≥ 3.22, C++17 compiler | MSVC / Xcode / Clang / GCC |
| JUCE 8 (fetched by CMake) | First configure downloads the framework |
| Linux GUI/audio libs | e.g. ALSA, X11, FreeType, (often) WebKit disabled in our flags |
| Built artifact | `Mixing Plugin Decoder.vst3` under the CMake build tree; copy into your OS VST3 folder |

See [VST_UI.md](VST_UI.md) for build/install commands per OS.

## Local `.env` (create by hand — no `.env.example`)

```bash
WAVES_VST3_PATH=/absolute/path/to/WavesPlugin.vst3
FABFILTER_VST3_PATH=/absolute/path/to/FabFilterPlugin.vst3
MPD_DATA_ROOT=data
MPD_CHECKPOINT_ROOT=checkpoints
MPD_SAMPLE_RATE=44100
```

## Important research caveat

“Recognizing which plugins were used on a song” is **not** solved by scanning the WAV alone. ST-ITO (and this UI) assume **you select the plugin chain**; the system estimates **parameter settings** for that chain so a re-render matches the target. Blind plugin identification (which vendor/effect was used) is a separate, harder problem and out of scope for the current method.
