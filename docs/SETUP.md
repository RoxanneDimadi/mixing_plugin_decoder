# Setup (fresh machine)

End state you are setting up for: **input a song WAV + selected plugins → output estimated mixer/plugin settings**. Research stages still follow ST-ITO (render pairs, embed, estimate, evaluate). Prefer **Waves** VST3, then **FabFilter**, for third-party plugins; use **pedalboard** built-ins for unit/quick tests.

This guide covers Windows (PowerShell + Git Bash) and macOS/Linux. Do **not** commit `.env`, audio, datasets, or weights.

---

## 1. Prerequisites

| Tool | Why | Notes |
|------|-----|-------|
| git | Clone / PR | 2.40+ |
| [uv](https://docs.astral.sh/uv/) | Python env + deps | Pins Python 3.12 |
| [mise](https://mise.jdx.dev/) (optional) | Task runner (`mise.toml`) | Nice-to-have; scripts work via `uv run` |
| Disk | Smoke checkpoints only | ~1–4 GB (`docs/DATA_DOWNLOADS.md`); full MUSDB+ckpts ~26 GB (optional) |
| RAM | Rendering + ITO | 16 GB comfortable; 8 GB for quick tests |

### Install uv

**Windows (PowerShell):**

```powershell
irm https://astral.sh/uv/install.ps1 | iex
```

**Windows (Git Bash) / macOS / Linux:**

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### Install mise (optional)

```bash
curl https://mise.run | sh
```

Windows PowerShell: see https://mise.jdx.dev/getting-started.html

---

## 2. Clone and install Python deps

Intended GitHub remote (when mirroring): `https://github.com/RoxanneDimadi/mixing_plugin_decoder`

User local Windows folder (docs only — **never commit this path**):  
`C:\Users\roxy\Documents\personal projects\mixing_plugin_decoder`

**PowerShell:**

```powershell
cd "$env:USERPROFILE\Documents\personal projects"
git clone https://github.com/RoxanneDimadi/mixing_plugin_decoder.git
cd mixing_plugin_decoder
uv sync --all-extras
uv run python -c "import mixing_plugin_decoder as m; print(m.__version__)"
```

**Git Bash / macOS / Linux:**

```bash
git clone https://github.com/RoxanneDimadi/mixing_plugin_decoder.git
cd mixing_plugin_decoder
uv sync --all-extras
uv run python -c "import mixing_plugin_decoder as m; print(m.__version__)"
```

What `uv sync` does:

- Creates `.venv` with **Python 3.12** (see `.python-version` / `requires-python` in `pyproject.toml`).
- Installs runtime deps (numpy, pedalboard, optuna, cma, torch, …) and optional `dev` extras (pytest, ruff).

Verify:

```bash
uv run python --version   # expect Python 3.12.x
uv run ruff --version
uv run pytest --version
```

---

## 3. Download assets (size-gated)

See **[DATA_DOWNLOADS.md](DATA_DOWNLOADS.md)** for the full size table. **Ask before any download set > 30 GB.**

Unit tests, `mise run quick`, and `mise run e2e-smoke` **do not** need MUSDB. Smoke prefers synthetic clips + optional AFx-Rep (~1.16 GiB).

```bash
uv run python scripts/download_assets.py --inventory   # sizes only
mise run download-smoke                                  # AFx-Rep only
# Full MUSDB18-HQ (~22.7 GB) is optional and opt-in:
# uv run python scripts/download_assets.py --with-musdb
```

### Optional MUSDB18-HQ (full experiment)

- **Link / license:** https://sigsep.github.io/datasets/musdb.html (HQ variant; research license — read before use).
- **Size:** ~22.7 GB zip.
- **Layout expected by configs:**

```text
data/musdb18hq/
  train/<song_name>/{mixture,drums,bass,other,vocals}.wav
  test/<song_name>/...
```

**Check (after download + unzip):**

```bash
uv run python -c "from pathlib import Path; p=Path('data/musdb18hq/train'); print('train songs', len(list(p.glob('*'))))"
```

Keep `data/` gitignored. Set `MPD_DATA_ROOT` in `.env` if you store data elsewhere (for example the course tree with `raw/musdb18hq` + `processed/aalto`). Then:

```bash
uv run python scripts/render_data.py --from-musdb --limit-songs 4
uv run python scripts/render_data.py --from-aalto --limit 32
```

---

## 4. Download model checkpoints

Place under `checkpoints/` (gitignored) or `$MPD_CHECKPOINT_ROOT`:

| Checkpoint | Role | Destination | Approx size |
|------------|------|-------------|-------------|
| AFx-Rep (ST-ITO) | Primary effects-aware encoder | `checkpoints/afx_rep.pt` | ~1.16 GiB |
| LAION-CLAP | Baseline / fallback embedding | `checkpoints/clap.pt` | ~2.35 GiB |

```bash
mise run download-smoke          # AFx-Rep
mise run download-clap           # optional CLAP
```

Without these files the code **falls back** to mel-spectrogram statistics so imports and unit tests still work. Point YAML keys `embedding.afx_rep_checkpoint` / `embedding.clap_checkpoint` at your paths. Do not commit binaries.

---

## 5. Third-party VST3 (Waves, then FabFilter)

Product path preference: **Waves → FabFilter → pedalboard (tests only)**.
Only load VST3 paths you trust — see [SECURITY.md](../SECURITY.md).

### Find the binary path

**Windows (typical):**

```text
C:\Program Files\Common Files\VST3\<Vendor>\<Plugin>.vst3
```

**macOS:**

```text
/Library/Audio/Plug-Ins/VST3/<Plugin>.vst3
~/Library/Audio/Plug-Ins/VST3/<Plugin>.vst3
```

**Linux:**

```text
~/.vst3/<Plugin>.vst3
/usr/lib/vst3/<Plugin>.vst3
```

Install the vendor’s VST3 build, accept their license, and note the absolute path to the `.vst3` bundle (or entry binary).

### Create `.env` by hand (no `.env.example`)

In the repo root, create a file named `.env` with **exactly** these variable names:

```bash
# Required for Waves-first product runs
WAVES_VST3_PATH=/absolute/path/to/YourWavesPlugin.vst3

# Next vendor after Waves
FABFILTER_VST3_PATH=/absolute/path/to/YourFabFilterPlugin.vst3

# Optional overrides
MPD_DATA_ROOT=data
MPD_CHECKPOINT_ROOT=checkpoints
MPD_SAMPLE_RATE=44100
MPD_REPO_ROOT=/absolute/path/to/mixing_plugin_decoder
```

**Windows example line (PowerShell-created file contents):**

```bash
WAVES_VST3_PATH=C:/Program Files/Common Files/VST3/Waves/SomePlugin.vst3
FABFILTER_VST3_PATH=C:/Program Files/Common Files/VST3/FabFilter/Pro-Q.vst3
```

Configs: `configs/plugins_waves.yaml` (`env_var: WAVES_VST3_PATH`), `configs/plugins_fabfilter.yaml` (`env_var: FABFILTER_VST3_PATH`).

`.env` is gitignored. Never commit plugin paths or binaries.

---

## 6. Unit tests, quick test, and e2e smoke

```bash
uv run ruff check .
uv run pytest
uv run python scripts/quick_test.py
# Full smoke: sync + pytest + synthetic estimation + estimate_from_request bridge
mise run e2e-smoke
# or: mise run check && mise run quick
```

Expected success signals:

- `ruff check` exits 0.
- `pytest` shows passed tests (synthetic sine/noise only).
- `quick_test.py` prints a JSON summary and ends with `quick_test: ok`.
- `e2e_smoke.py` writes `outputs/e2e_smoke/e2e_smoke_result.json` with true vs estimated params and `e2e_smoke: ok`.

No MUSDB, VST3, or checkpoints required for this step. Waves/FabFilter remain **local-only** via `.env`.

---

## 7. Full pipeline (stage by stage)

| Stage | Command | Expected output | Rough runtime |
|-------|---------|-----------------|---------------|
| Render pairs | `mise run render-data` | `data/manifests/renders.csv` + `.quality.json` | minutes–hours (MUSDB); seconds (synthetic scaffold) |
| Embed | `mise run embed` | `outputs/embeddings/...` | depends on corpus / GPU |
| Estimate (ITO) | `mise run estimate-ito` | `outputs/ito/ito_result.json` (true vs estimated settings) | seconds–minutes per clip × budget |
| Train regressor | `mise run train-regressor` | `outputs/regressor/regressor_metrics.json` | minutes on synthetic; longer on full data |
| Evaluate RQ1–3 | `mise run evaluate` | `outputs/reports/evaluation.json` | minutes |
| Listening prep | `mise run listening-prep` | `outputs/listening/protocol.json` | seconds |

Song-based splits are enforced in code (`song_based_split`); do not use plain `train_test_split` on rows. Data-quality checks run on manifests (duplicates, missing values, dtypes, parameter-range imbalance). Parameters with no audible effect are marked **non-identifiable** and excluded from failure tallies.

---

## 8. Troubleshooting

| Symptom | Fix |
|---------|-----|
| Wrong Python | `uv python pin 3.12` then `uv sync --all-extras`; confirm `uv run python --version` |
| `pedalboard` / plugin won't load | Confirm OS architecture; use absolute `WAVES_VST3_PATH` / `FABFILTER_VST3_PATH`; try pedalboard built-ins first (`mise run quick`) |
| Missing data | Create `data/musdb18hq/...` or set `MPD_DATA_ROOT`; scaffold scripts fall back to synthetic clips |
| Import errors for CLAP / AFx-Rep | Optional; mel-stats fallback is intentional until checkpoints exist |
| CI has no VST | Expected — unit tests never require Waves/FabFilter binaries |

---

## Pulling this work into your Windows folder

Once the PR branch is available on the remote you use:

```powershell
cd "$env:USERPROFILE\Documents\personal projects\mixing_plugin_decoder"
git fetch origin
git checkout e2e-plugin-path   # or main after merge
uv sync --all-extras
mise run e2e-smoke
```

Or merge via the open PR into `main`, then `git pull origin main`.
