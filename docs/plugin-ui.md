# Mixing Plugin Decoder — plugin UI

Preview of the JUCE editor (`native/plugin/Source/PluginEditor.*`), window size **720×560**.

![Mixing Plugin Decoder plugin UI](images/mixing-plugin-decoder-ui.png)

## What you see

| Control | Role |
|---------|------|
| **Mixing Plugin Decoder** / `v0.1.0` | Title and CMake `PROJECT_VERSION` |
| **Load dry WAV** / **Load target WAV** | File choosers for dry song and processed reference |
| Path labels | `Dry:` / `Target:` (show `(none)` until files are chosen) |
| Chain combo | `Pedalboard (tests)`, `Waves (WAVES_VST3_PATH)`, `FabFilter (FABFILTER_VST3_PATH)` |
| Optimizer combo | `cmaes`, `optuna`, `random` |
| Budget slider | Trial budget **8–256** (default **64**), text box on the right |
| **Estimate settings** | Queue real estimation on a background thread |
| **Simulate (offline)** | Exercise the results panel without spawning Python |
| Status | `Ready`, or busy / already-running messages |
| Results panel | Read-only monospaced table of estimated vs true / normalized values |

Chrome: outer fill `#12151c`, inset rounded panel `#2a3140` (10px inset, 10px corner radius). No custom `LookAndFeel` class — default JUCE widgets on that paint.

## Image note

The PNG above is a **source-faithful mock** rendered from `PluginEditor` layout constants and labels (not a live Standalone/VST3 screenshot). Architecture and build details: [VST_UI.md](VST_UI.md).
