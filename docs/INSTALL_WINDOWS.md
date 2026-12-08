# Install on Windows (VST3 + Standalone)

Download CI-built binaries from GitHub Actions, or build locally with Visual Studio (MSVC) + CMake. The plugin estimates mixer/plugin settings from a song WAV plus a selected chain (ST-ITO); audio remains a realtime-safe pass-through while estimation runs on a background thread.

## Prerequisites

| Tool | Notes |
|------|--------|
| **Visual Studio 2022+ Build Tools** | Desktop development with C++ (MSVC). CI uses Ninja after `msvc-dev-cmd`. |
| **CMake** | ≥ 3.22 |
| **Git** | For clone / SHA labels |
| **uv + Python 3.12** | Estimator bridge (`scripts/estimate_from_request.py`) |
| **mise** (optional) | `mise run native-test` / `mise run test` |

Waves / FabFilter VST3 binaries are **local-only** (licensed installs). They are never committed and are not available in CI.

## A) Download CI artifacts (recommended)

Workflow: `.github/workflows/windows-vst.yml` (`windows-vst` in the Actions tab).

Triggers: pull requests, pushes to `main`, `workflow_dispatch`, and version tags `v*`.

### Where to find them in the Actions UI

1. Open the repo on GitHub → **Actions**.
2. Select workflow **windows-vst**.
3. Open a green run → scroll to **Artifacts**.
4. Download **`mixing-plugin-decoder-windows-<full-sha>`**.

### Artifact names / paths inside the zip

| Name | What it is |
|------|------------|
| `MixingPluginDecoder-Standalone.exe` | JUCE Standalone (no DAW required) |
| `MixingPluginDecoder.vst3/` | VST3 bundle directory |
| `MixingPluginDecoder.vst3.zip` | Same bundle, zipped for easier download |
| `version.txt` | Short git SHA, version `0.1.0`, manufacturer/plugin codes |

Tag builds (`v*`) also attach the Standalone `.exe`, `.vst3.zip`, and `version.txt` to the GitHub Release when the remote supports releases.

## B) Build locally

### PowerShell

Pick a generator that matches your install (`Visual Studio 17 2022`, `Visual Studio 18 2026`, or `Ninja` from an “x64 Native Tools” / Developer PowerShell). CI uses Ninja.

```powershell
cd path\to\mixing_plugin_decoder

# Core Catch2 tests (VS multi-config example)
cmake -S native/core -B native/core/build -G "Visual Studio 17 2022" -A x64 -DMPD_CORE_BUILD_TESTS=ON
cmake --build native/core/build --config Release
ctest --test-dir native/core/build -C Release --output-on-failure

# Or Ninja (single-config; same pattern CI uses):
# cmake -S native/core -B native/core/build -G Ninja -DCMAKE_BUILD_TYPE=Release -DMPD_CORE_BUILD_TESTS=ON
# cmake --build native/core/build
# ctest --test-dir native/core/build --output-on-failure

# VST3 + Standalone (fetches JUCE 8.0.6 once)
cmake -S native/plugin -B native/plugin/build -G "Visual Studio 17 2022" -A x64 `
  -DMPD_FETCH_JUCE=ON -DMPD_BUILD_VST3=ON -DMPD_CORE_BUILD_TESTS=OFF
cmake --build native/plugin/build --config Release
```

Artifacts land under:

`native/plugin/build/MixingPluginDecoder_artefacts/Release/` (VS multi-config)  
or `native/plugin/build/MixingPluginDecoder_artefacts/` (Ninja / single-config)

- `Standalone/*.exe`
- `VST3/*.vst3`

### Git Bash

Same `cmake` / `cmake --build` / `ctest` commands work from Git Bash if `cmake` and MSBuild are on `PATH` (or run from an “x64 Native Tools” shell).

## Install the VST3

1. Copy `MixingPluginDecoder.vst3` to:

   `C:\Program Files\Common Files\VST3\`

   (Administrator rights may be required.)

2. Rescan plugins in your DAW:
   - **Ableton Live:** Preferences → Plug-Ins → Rescan
   - **FL Studio:** Options → Manage plugins → Find plugins
   - **Reaper:** Preferences → Plug-ins → VST → Clear cache/re-scan

3. Insert **Mixing Plugin Decoder** on a track (Fx / Analyzer category).

## Run Standalone (no DAW)

Double-click `MixingPluginDecoder-Standalone.exe`. Load a **dry WAV** (unprocessed input) and a **target WAV** (processed reference), pick a chain preset, then **Simulate (offline)** or **Estimate settings**.

Estimation never runs on the audio thread; `processBlock` stays pass-through (with host bypass + NaN/Inf scrubbing).

## `.env` for Waves then FabFilter

Create an uncommitted `.env` in the repo root (there is no `.env.example`):

```bat
WAVES_VST3_PATH=C:\Program Files\Common Files\VST3\YourWavesPlugin.vst3
FABFILTER_VST3_PATH=C:\Program Files\Common Files\VST3\FabFilter Plugin.vst3
MPD_DATA_ROOT=data
MPD_CHECKPOINT_ROOT=checkpoints
MPD_SAMPLE_RATE=44100
```

Product preference: **Waves first**, then **FabFilter**. Pedalboard presets are for tests / offline demos.

For the Python bridge to find the repo when the DAW cwd differs, keep the checkout intact and ensure `uv` is on `PATH`. The Standalone also walks upward from the executable to locate `pyproject.toml`.

## DAW smoke checklist

- [ ] Plugin appears after VST3 copy + rescan (Ableton / FL / Reaper).
- [ ] Editor opens; version label shows `0.1.0`.
- [ ] Audio passes through with no dropouts while idle.
- [ ] **Simulate (offline)** fills the results table without Python.
- [ ] Session recall: save the DAW project, reload, dry/target paths and APVTS chain/budget/optimizer restore.
- [ ] Host bypass toggles without dropouts; audio stays finite (no NaN/Inf blow-ups).
- [ ] With `.env` + `uv sync`, **Estimate settings** completes (or shows a clear error if Python/repo root is missing).
- [ ] Switching away from the track and back does not crash (state get/set).

## Troubleshooting

| Symptom | Likely cause / fix |
|---------|---------------------|
| Not listed in DAW | Wrong install folder; rescan; confirm `MixingPluginDecoder.vst3` under `Common Files\VST3` |
| Wrong arch | Use the x64 CI / VS `x64` build; most DAWs need 64-bit VST3 |
| Windows Defender quarantine | Unblock/allow the unsigned `.exe` / `.vst3` (see signing note) |
| Missing `VCRUNTIME` / MSVC DLL | Install [VC++ Redistributable x64](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist) |
| Estimate fails immediately | `uv` / Python not on `PATH`; DAW cwd not the repo — use Standalone from the checkout or fix PATH |
| Waves / FabFilter preset empty path | `.env` missing or path wrong; vars are local-only |
| Plugin loads then silent | Expected until you apply estimated settings elsewhere; this build is an analyzer UI |

## Unsigned binaries / code signing (future work)

CI artifacts are **not code-signed**. SmartScreen / Defender may warn. Authenticode signing with a purchased certificate is planned future work and is intentionally out of scope for this workflow.

## Related docs

- [VST_UI.md](VST_UI.md) — architecture (core vs plugin, threading)
- [SETUP.md](SETUP.md) — full research environment
- [DATA_DOWNLOADS.md](DATA_DOWNLOADS.md) — datasets / checkpoints
