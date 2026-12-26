# Results

Full MUSDB and Waves/FabFilter runs are pending. The tables below use pedalboard's compressor and reverb. For how the test is built and why it was rebuilt, see [WORKFLOW_REVIEW.md](WORKFLOW_REVIEW.md).

**Baselines before trusting accuracy:** always answering the training median, and random search with the same render budget.

Only the reverb's freeze switch is left out of scoring. It is pinned off.

Reproduce (about 1 GB of downloads, then roughly 10 minutes of training and 20 of
scoring on 4 cores):

```bash
uv run python scripts/fetch_real_audio.py
uv run python scripts/accuracy_check.py --force-train
# -> outputs/reports/accuracy_check.json
```

---

## Recovering the settings (compressor + reverb)

Mean absolute error per setting, from 0 (exact) to 1 (opposite end of the range). Ratio,
attack and release are measured on a log scale. Every clip comes from a source that was
not used in training. "Always the median" ignores the audio, so anything not clearly below
it has not been recovered. Measured 2026-12-26, 300 renders per search.

### Held-out drums, instruments and synthetic music (60 clips, 28 sources)

| Setting | Always the median | Old version | Regressor only | **New version** | Beats the median? |
|---|---|---|---|---|---|
| compressor threshold_db | 0.190 | 0.220 | 0.121 | **0.093** | yes |
| compressor ratio | 0.239 | 0.287 | 0.200 | **0.162** | yes |
| compressor attack_ms | 0.222 | 0.374 | 0.212 | **0.156** | yes |
| compressor release_ms | 0.250 | 0.273 | 0.203 | **0.158** | yes |
| reverb room_size | 0.250 | 0.224 | 0.056 | **0.021** | yes |
| reverb damping | 0.210 | 0.270 | 0.099 | **0.072** | yes |
| reverb wet_level | 0.238 | 0.372 | 0.069 | **0.041** | yes |
| reverb dry_level | 0.237 | 0.268 | 0.062 | **0.026** | yes |
| reverb width | 0.224 | 0.332 | 0.051 | **0.033** | yes |
| **mean** | 0.229 | 0.291 | 0.119 | **0.084** | |
| audio distance, dB | 3.30 | 4.31 | 0.68 | **0.23** | |

### Piano, never used in training (60 clips, 42 sources)

| Setting | Always the median | Old version | Regressor only | **New version** | Beats the median? |
|---|---|---|---|---|---|
| compressor threshold_db | 0.179 | 0.185 | 0.103 | **0.098** | yes |
| compressor ratio | 0.212 | 0.252 | 0.164 | **0.167** | **not shown** |
| compressor attack_ms | 0.203 | 0.514 | 0.197 | **0.104** | yes |
| compressor release_ms | 0.246 | 0.282 | 0.266 | **0.128** | yes |
| reverb room_size | 0.263 | 0.242 | 0.111 | **0.053** | yes |
| reverb damping | 0.245 | 0.356 | 0.200 | **0.081** | yes |
| reverb wet_level | 0.222 | 0.370 | 0.095 | **0.077** | yes |
| reverb dry_level | 0.230 | 0.215 | 0.082 | **0.063** | yes |
| reverb width | 0.304 | 0.379 | 0.191 | **0.068** | yes |
| **mean** | 0.234 | 0.311 | 0.157 | **0.093** | |
| audio distance, dB | 1.88 | 1.21 | 0.63 | **0.17** | |

The gate currently **fails**, on one setting: compressor ratio on piano. The "beats the
median" column needs the whole 95% interval of the improvement to be above zero, resampling
whole sources.

The old version is commit `892abb6`, trained with its own script and run at the plugin's
default of 96 renders on the same clips, in mono as it did then. It scored worse than
ignoring the audio. The new version uses 300 renders, so part of the gain may come from the
longer search.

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

Targets here are rendered with the same plugins the search uses. That is **not** evidence that finished commercial mixes, or Waves/FabFilter chains, can be reverse-engineered.
