# Results

Product framing: estimated settings are reported **next to true settings** (normalized 0–1 and native units where available). Full MUSDB + Waves/FabFilter runs are pending; tables below are methodology scaffolds filled by `scripts/evaluate.py` / experiment jobs.

**Baselines before trusting accuracy:** random-search with the same render budget, and mel-stats embeddings when AFx-Rep weights are absent. Report song-split leakage checks and data-quality warnings alongside metrics.

Non-identifiable parameters (no audible effect on the clip) are listed separately and **not** counted as estimator failures.

---

## RQ1 — Parameter recovery accuracy

**Metric:** mean absolute error (MAE) on normalized parameters in \([0,1]\), per parameter, with bootstrap 95% CIs. Identifiable parameters only.

| Parameter | Method | MAE | 95% CI | n | Notes |
|-----------|--------|-----|--------|---|-------|
| *TBD* | random_search | — | — | — | baseline |
| *TBD* | ito_cmaes | — | — | — | |
| *TBD* | ito_optuna | — | — | — | |
| *TBD* | regressor | — | — | — | |

### Non-identifiable parameters (excluded from failure counts)

| Parameter | Plugin | Reason |
|-----------|--------|--------|
| `*:reverb:freeze_mode` | pedalboard Reverb | typically inaudible / unused on short clips |
| `*:delay:feedback` | pedalboard Delay | weak on short clips; review before scoring |

---

## RQ2 — Re-rendered audio closeness

After applying estimated settings to the dry clip, compare to the target:

| Method | MR-STFT loss ↓ | Embedding L2 ↓ | Loudness diff (dB) | n |
|--------|----------------|----------------|--------------------|---|
| random_search | — | — | — | — |
| ito_cmaes | — | — | — | — |
| ito_optuna | — | — | — | — |
| regressor | — | — | — | — |

---

## RQ3 — Blind listening

Protocol: see `listening_protocol()` / `outputs/listening/protocol.json` (MUSHRA-inspired). Human scores go here:

| Condition | Mean score (0–100) | 95% CI | n listeners |
|-----------|--------------------|--------|-------------|
| hidden_reference_target | — | — | — |
| anchor_dry | — | — | — |
| ito_cmaes | — | — | — |
| ito_optuna | — | — | — |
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
