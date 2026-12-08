# Results

Product framing: estimated settings are reported **next to true settings** (normalized 0–1 and native units where available). Full MUSDB + Waves/FabFilter runs are pending; tables below include the offline **synthetic pedalboard** accuracy gate plus placeholders for full experiment jobs.

**Baselines before trusting accuracy:** random-search with the same render budget, and mel-stats embeddings when AFx-Rep weights are absent. Report song-split leakage checks and data-quality warnings alongside metrics.

Non-identifiable parameters (no audible effect on the clip) are listed separately and **not** counted as estimator failures.

Reproduce the offline gate:

```bash
uv run python scripts/accuracy_check.py --force-train
# → outputs/reports/accuracy_check.json
```

---

## Offline synthetic gate (compressor + reverb)

Held-out synthetic clips (`scripts/accuracy_check.py`, 16 trials, mel-stats embedding).

| Method | Identifiable MAE ↓ | Embedding L2 ↓ | Notes |
|--------|--------------------|----------------|-------|
| random_weak (budget 24) | ~0.25 | ~1.35 | weak baseline |
| cmaes (budget 80) | ~0.21 | ~0.36 | ITO alone |
| **cmaes + regressor warm-start** | **~0.19** | **~0.25** | **product / VST bridge default** |
| regressor alone | ~0.18 | ~1.54 | good params, weaker audio match |

Gates enforced by the script:

- Product identifiable MAE ≤ 0.28
- Product embedding L2 ≤ 0.85
- Product audio match beats weak random

Song-based train/test for the regressor: 24 songs × 6 clips, `test_size=0.2`, no song ID leakage (`song_based_split`).

---

## RQ1 — Parameter recovery accuracy

**Metric:** mean absolute error (MAE) on normalized parameters in \([0,1]\), per parameter, with bootstrap 95% CIs. Identifiable parameters only.

| Parameter | Method | MAE | 95% CI | n | Notes |
|-----------|--------|-----|--------|---|-------|
| identifiable (macro) | random_weak | ~0.25 | — | 16 | synthetic gate |
| identifiable (macro) | ito_cmaes | ~0.21 | — | 16 | synthetic gate |
| identifiable (macro) | ito_cmaes_warm | ~0.19 | — | 16 | synthetic gate |
| identifiable (macro) | regressor | ~0.18 | — | 16 | synthetic gate |
| *TBD per-param MUSDB* | — | — | — | — | pending full data |

### Non-identifiable parameters (excluded from failure counts)

| Parameter | Plugin | Reason |
|-----------|--------|--------|
| `*:reverb:freeze_mode` | pedalboard Reverb | typically inaudible / unused on short clips |
| `*:reverb:width` | pedalboard Reverb | weak on mono/short synthetic clips |
| `*:reverb:damping` | pedalboard Reverb | weakly identifiable under mel-stats |
| `*:compressor:attack_ms` | pedalboard Compressor | weak on short clips |
| `*:compressor:release_ms` | pedalboard Compressor | weak on short clips |
| `*:delay:feedback` | pedalboard Delay | weak on short clips; review before scoring |

---

## RQ2 — Re-rendered audio closeness

After applying estimated settings to the dry clip, compare to the target:

| Method | MR-STFT loss ↓ | Embedding L2 ↓ | Loudness diff (dB) | n |
|--------|----------------|----------------|--------------------|---|
| random_weak | — | ~1.35 | — | 16 |
| ito_cmaes | — | ~0.36 | — | 16 |
| ito_cmaes_warm | — | ~0.25 | — | 16 |
| regressor | — | ~1.54 | — | 16 |

---

## RQ3 — Blind listening

Protocol: see `listening_protocol()` / `outputs/listening/protocol.json` (MUSHRA-inspired). Human scores go here:

| Condition | Mean score (0–100) | 95% CI | n listeners |
|-----------|--------------------|--------|-------------|
| hidden_reference_target | — | — | — |
| anchor_dry | — | — | — |
| ito_cmaes | — | — | — |
| ito_cmaes_warm | — | — | — |
| regressor | — | — | — |
| random_search | — | — | — |

---

## Data quality & split hygiene

Always log before interpreting accuracy:

- Duplicate rows, missing values, dtypes (`run_data_quality_checks`).
- Parameter-range imbalance (mass near 0/1).
- Song/group leakage: train and test song ID sets must be disjoint.

| Check | Status |
|-------|--------|
| Song-based split | enforced in code |
| Plain `train_test_split` | forbidden |
| Quality JSON beside manifests | `*.quality.json` |
| Offline accuracy gate | `scripts/accuracy_check.py` |

## Caveat

Synthetic / pedalboard results are **not** evidence that reverse-engineering works on real commercial mixes. Treat MUSDB + licensed VST3 + AFx-Rep numbers as unfinished until logged here.
