# Reproducibility (ML / audio checklist)

Inspired by [VoxEffects](https://github.com/nii-yamagishilab/VoxEffects) determinism checks, [spotify/pedalboard](https://github.com/spotify/pedalboard) CI testing, and ST-ITO’s fixed optim entrypoints.

## Locked steps this repo expects

1. **Pin environment** — `uv sync` + committed `uv.lock` (Python 3.12).
2. **Inventory assets** — `uv run python scripts/download_assets.py --inventory` (no surprise downloads).
3. **Create/load model** — `mise run ensure-regressor` → `checkpoints/regressor.pt`.
4. **Song-based splits** — never random row splits (`src/mixing_plugin_decoder/data/splits.py`).
5. **Seeded estimation** — ITO / regressor configs take an explicit `seed`.
6. **Baseline gate** — `scripts/accuracy_check.py` must beat always answering the training median, setting by setting.
7. **Protocol files** — evaluate against `protocols/*.csv` when running batch eval.
8. **Determinism smoke** — `scripts/check_reproducibility.py` (same seed → same param digests).

## Commands

```bash
uv sync --all-extras
uv run ruff check .
uv run pytest
uv run python scripts/check_reproducibility.py
uv run python scripts/accuracy_check.py
uv run python scripts/run_optim.py path/to/dry.wav --target path/to/wet.wav --budget 64
```

## Compared to peer projects

| Peer | Practice | This repo |
|------|----------|-----------|
| [csteinmetz1/st-ito](https://github.com/csteinmetz1/st-ito) | `scripts/run_optim.py` dry/target CLI | `scripts/run_optim.py` |
| [nii-yamagishilab/VoxEffects](https://github.com/nii-yamagishilab/VoxEffects) | Fixed protocols + local render check | `protocols/` + `check_reproducibility.py` |
| [spotify/pedalboard](https://github.com/spotify/pedalboard) | pytest DSP invariants + CI matrix | `tests/test_dsp_invariants.py` + `python-ci.yml` |
| DeepAFx-ST | Self-supervised style transfer eval | RQ1–RQ3 scaffolds in `evaluation/` |

## Still missing for paper-grade runs

- Vendored AFx-Rep forward (checkpoint download exists; Lightning module not shipped).
- Full MUSDB render + logged RQ tables (placeholders in `docs/RESULTS.md`).
- Human listening scores (protocol exists; audio materials via `listening_prep.py`).
