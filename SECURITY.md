# Security notes

## Secrets and local paths

- Never commit `.env` or machine-specific paths.
- Plugin binaries, weights, and audio belong outside git (see `.gitignore`).

## Third-party VST3 loading

The estimator can load Waves / FabFilter (or other) VST3 modules via environment variables:

- `WAVES_VST3_PATH`
- `FABFILTER_VST3_PATH`

Treat those paths like executable code: only point them at plugins you trust and installed yourself. The host process (DAW or Standalone) loads the module; this project does not sandbox third-party plugins.

Prefer Pedalboard built-ins for automated tests so CI does not depend on proprietary binaries.

## Reporting

If you find a safety issue in this repository’s own code (not a third-party vendor plugin), open a GitHub issue with repro steps and avoid attaching proprietary plugin binaries.
