# Mixer Decoder — plugin UI

Preview of the JUCE editor (`native/plugin/Source/PluginEditor.*` + `LookAndFeel_MPD.*`), default window **760×640** (resizable **600×480**–**1400×1000**). Hosts apply their own UI scale; the editor does not call `setScaleFactor`.

![Mixer Decoder plugin UI](images/mixing-plugin-decoder-ui.png)

## What you see

| Control | Role |
|---------|------|
| **Mixer Decoder** / subtitle / `v0.1.0` | Title, one-line purpose, CMake `PROJECT_VERSION` |
| **SOURCES** | Section: load audio for matching |
| **Load dry WAV** | File chooser — **dry WAV = unprocessed input** song/source |
| **Load target WAV** | File chooser — **target WAV = processed reference** mix to match |
| Path labels | `Dry (unprocessed input):` / `Target (processed reference):` (`(none)` until chosen) |
| **MATCHING** | Section: chain, optimizer, budget, run actions |
| Chain combo | `Detect effects automatically` (default), `Pedalboard (compressor + reverb)`, `Waves (WAVES_VST3_PATH)`, `FabFilter (FABFILTER_VST3_PATH)` |
| Optimizer combo | `cmaes`, `optuna`, `random`, `regressor` |
| Embedding combo | `mel_stats`, `afx_rep`, `clap`; used only when the target is not the dry WAV processed |
| Budget slider | Trial budget **8–4096** (default **800**), text box on the right (APVTS-attached) |
| **Estimate settings** | Primary action — queue real estimation on a background thread |
| **Simulate (offline)** | Secondary — exercise results without spawning Python |
| **Export JSON** | Save the last result |
| Status | Ready / busy / already-running (high-contrast colour), then the effects found |
| **RESULTS** | Table of estimated settings in real units (Hz, dB, ms) beside **Knob now**, the current knob position (not the true setting) |

Chrome: outer fill `#0e1218`; raised section panels `#1a222d` with `#3a4658` borders; accent `#3db8a0` (section labels + primary button + slider fill). Widget chrome lives in `LookAndFeel_MPD` — the editor owns layout, APVTS attachments, and a11y titles/tooltips/focus order.

## Dry vs target

| Term | Meaning |
|------|---------|
| **Dry WAV** | Unprocessed input — the song/source before the mixer/plugin chain. |
| **Target WAV** | Processed reference — the mix you want the chosen chain to match. |

## Image note

The PNG above is a **source-faithful mock** of the redesigned editor (layout constants, palette, and labels from `PluginEditor` / `LookAndFeel_MPD`) — not a live Standalone/VST3 screenshot. Architecture and build details: [VST_UI.md](VST_UI.md).
