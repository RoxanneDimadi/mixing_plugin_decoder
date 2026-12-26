# C++ VST3 plugin UI

Editor layout preview (mock): [plugin-ui.md](plugin-ui.md).

## Product flow

1. Load the **Mixer Decoder** VST3 in a DAW (or the JUCE Standalone build).
2. Choose a **dry WAV** (unprocessed input song) and a **target WAV** (processed reference mix to match), with the buttons or by **drag-and-drop** (left half = dry, right half = target).
3. Leave the chain on **Detect effects automatically**, or fix it: pedalboard (compressor + reverb), **Waves**, or **FabFilter**. Detection sends an empty chain to the bridge, which needs `checkpoints/detector.pt` (`scripts/train_detector.py`).
4. Pick optimizer (`cmaes` / `optuna` / `random` / `regressor`) and embedding (`mel_stats` / `afx_rep` / `clap`).
5. Run estimation via the Python ST-ITO bridge — queued on a **background ThreadPool job**.
6. Compare **estimated**, in real units, with **knob now** (the current knob position, not the true setting; blank for detected effects) in the results **table**; export JSON for offline review. Non-identifiable parameters are flagged.

The plugin is a **realtime-safe pass-through** analyzer UI: `processBlock` does not touch disk or Python. Applying estimated settings into a live FX chain is future work.

### Dry vs target WAV

| Term | Meaning |
|------|---------|
| **Dry WAV** | Unprocessed input — the song/source before the mixer/plugin chain. |
| **Target WAV** | Processed reference — the mix you want the chosen chain to match. |

## Industry-standard hardening (this tree)

| Concern | Implementation |
|---------|----------------|
| Unique IDs | Manufacturer `Mpdr`, plugin code `Mpde`, bundle id `com.mixingplugindecoder.estimator` |
| Version | CMake `PROJECT_VERSION` (`0.1.0`) → `MPD_PLUGIN_VERSION` + JUCE `VERSION` |
| Buses | Stereo in/out (mono also accepted if matched) |
| Host params | `AudioProcessorValueTreeState`: `bypass`, `budget`, `optimizer`, `chain`; UI uses attachments; audio thread reads `getRawParameterValue` atomics only |
| Bypass | `getBypassParameter()` → APVTS `bypass` (VST3 host bypass); pass-through while bypassed |
| State save/restore | APVTS ValueTree + `pluginStateJson` (`EstimationRequest` via `mpd::PluginState`); legacy raw-JSON blobs still load |
| Threading | UI → `queueEstimation` → `juce::ThreadPool`; completion marshalled with `MessageManager::callAsync` |
| Audio callback | `ScopedNoDenormals`; zero-sample early return; clear unused outs; NaN/Inf scrub to 0; no locks/IO/Python |
| Editor | Custom `LookAndFeel_MPD`; sectioned layout; constrained resize (`600×480`–`1400×1000`); a11y titles/tooltips; focus order; contrast text; busy status; host applies scale (editor does not call `setScaleFactor`) |
| Model vs host | Estimator protocol + normalize/split helpers live in `native/core`; JUCE host is a thin UI shell |
| Formats | VST3 + Standalone |
| Vendor plugins | Waves / FabFilter paths from env (`WAVES_VST3_PATH`, `FABFILTER_VST3_PATH`); pedalboard for tests — see [SECURITY.md](../SECURITY.md) |
| Windows CI | `.github/workflows/windows-vst.yml` builds Release artifacts + runs Catch2 |

### Standards intentionally deferred

- Live wet FX apply / RTTransfer for DSP state (analyzer remains pass-through until that lands).

## Layout

| Path | Role |
|------|------|
| `native/core/` | Header-only C++17 library + Catch2 suite (no JUCE) |
| `native/plugin/` | JUCE 8.0.6 VST3 + Standalone editor/processor |
| `scripts/estimate_from_request.py` | JSON bridge from the UI into the Python estimator |

## Build C++ tests (no JUCE)

```bash
cmake -S native/core -B native/core/build -DMPD_CORE_BUILD_TESTS=ON
cmake --build native/core/build
ctest --test-dir native/core/build --output-on-failure
```

Or: `mise run native-test`

## Build VST3 + Standalone

```bash
cmake -S native/plugin -B native/plugin/build -DMPD_FETCH_JUCE=ON -DMPD_BUILD_VST3=ON
cmake --build native/plugin/build --config Release
```

Artifacts land under `native/plugin/build/MixingPluginDecoder_artefacts/`.

Windows install / CI download steps: [INSTALL_WINDOWS.md](INSTALL_WINDOWS.md).

### Install locations (copy `.vst3` manually)

- **Windows:** `C:\Program Files\Common Files\VST3\`
- **macOS:** `~/Library/Audio/Plug-Ins/VST3/` or `/Library/Audio/Plug-Ins/VST3/`
- **Linux:** `~/.vst3/`

Set `WAVES_VST3_PATH` / `FABFILTER_VST3_PATH` in `.env` before selecting those presets.
Set `MPD_REPO_ROOT` to this checkout when the VST3 is installed outside the repo tree.

## Offline UI demo

Use **Simulate (offline)** in the editor to exercise the results table without spawning Python.

## Research notes (VST ↔ song parameter recovery)

Method follows **ST-ITO** (Steinmetz et al., 2024):

- User provides the effect chain (VST3 or pedalboard).
- Search plugin parameters (CMA-ES / TPE) to minimize the spectral difference between re-rendered dry audio and the target.
- Embeddings (AFx-Rep, mel-stats, CLAP) are used only when the target is a different performance.
- Pedalboard loads VST3 via vendor path for non-differentiable plugins.
- The reverb's freeze switch is marked non-identifiable. It is assumed to be off.
- Train/test splits are **song-based** in the research pipeline (never plain random row splits).

References:

- Paper: https://arxiv.org/abs/2410.21233
- Code/models: https://github.com/csteinmetz1/st-ito
- Project downloads: [DATA_DOWNLOADS.md](DATA_DOWNLOADS.md)
