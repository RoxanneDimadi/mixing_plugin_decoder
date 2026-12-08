# Contributing

## Scope

This repo recovers mixing-plugin settings from dry/target audio (ST-ITO style). Prefer small, justified PRs.

## Native plugin (`native/plugin/`)

- Keep `processBlock` realtime-safe: no locks, allocations, file/network I/O, Python, or UI.
- Host-facing params live in `AudioProcessorValueTreeState`; the audio thread reads `getRawParameterValue` atomics only — never the ValueTree. Editor controls use APVTS attachments.
- Honor host bypass via `getBypassParameter()`; scrub NaN/Inf before leaving `processBlock`.
- Run estimation and other heavy work on a background thread; marshal UI updates with `MessageManager::callAsync`.
- Do not commit `.env`, audio, weights, or built `*.vst3` / artefacts (see `.gitignore`).
- Vendor Waves/FabFilter paths come only from `WAVES_VST3_PATH` / `FABFILTER_VST3_PATH` — never hard-code machine paths.
- In UI/docs copy: **dry WAV** = unprocessed input; **target WAV** = processed reference.

## Docs

Update `docs/VST_UI.md` when threading, state, or editor conventions change. If the editor layout changes visibly, refresh any plugin UI preview PNG in a follow-up.

## Commits

- Author as **RoxanneDimadi** only (`roxannedimadi@gmail.com`).
- Short, lowercase one-line subjects.
- **No** `Co-authored-by`, `Signed-off-by`, or other AI/tool attribution trailers.
