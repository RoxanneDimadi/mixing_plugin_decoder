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

At the time of these tables the gate **failed** on one setting: compressor ratio on piano. The "beats the
median" column needs the whole 95% interval of the improvement to be above zero, resampling
whole sources.

The old version is commit `892abb6`, trained with its own script and run at the plugin's
default of 96 renders on the same clips, in mono as it did then. It scored worse than
ignoring the audio. The new version uses 300 renders, so part of the gain may come from the
longer search.

### After adding guitar and singing to the training data

The tables above predate that change. Retrained on 2026-12-26 with GuitarSet and VocalSet included,
and scored on 60 clips per column. The held-out clips changed too, so the held-out column cannot be
compared directly with the first table. The piano clips are the same.

| Setting | Held-out: median, new version | Piano: median, new version |
|---|---|---|
| compressor threshold_db | 0.180, 0.097 | 0.178, 0.087 |
| compressor ratio | 0.248, 0.236 * | 0.212, 0.170 * |
| compressor attack_ms | 0.221, 0.158 | 0.203, 0.150 * |
| compressor release_ms | 0.266, 0.175 | 0.246, 0.092 |
| reverb room_size | 0.249, 0.031 | 0.262, 0.052 |
| reverb damping | 0.211, 0.050 | 0.245, 0.095 |
| reverb wet_level | 0.236, 0.043 | 0.222, 0.073 |
| reverb dry_level | 0.227, 0.035 | 0.230, 0.053 |
| reverb width | 0.225, 0.029 | 0.304, 0.072 |
| **mean** | 0.229, **0.095** | 0.233, **0.094** |

An asterisk means not shown to beat the median. The gate still **fails**, now on ratio in both
columns and attack on piano. On piano the mean did not change in any meaningful way (0.093 before),
so the extra data did not make this preset more accurate there.

## Finding the effects

Measured 2026-12-26. Each clip was run through a random mix of 13 effects (three on average,
sometimes none), and the detector was given only the dry and processed audio. The guitarists
and singers were not used in training. Piano was never used in training at all.

Reproduce (3.7 GB of downloads, then about 30 minutes of training and 15 of scoring on 4 cores):

```bash
uv run python scripts/fetch_real_audio.py
uv run python scripts/train_detector.py
uv run python scripts/detector_accuracy.py
uv run python scripts/detector_accuracy.py --split unseen --families piano --trials 60
```

| | Guitar | Vocals | Piano |
|---|---|---|---|
| Clips / separate sources | 100 / 2 | 100 / 6 | 60 / 37 |
| Old detector: every effect right, none extra | 20% | 19% | 28% |
| Old detector: effects found | 46% | 44% | 45% |
| Old detector: right when it names one | 46% | 44% | 45% |
| **New detector**: every effect right, none extra | 48% | 47% | 60% |
| **New detector**: effects found | 77% | 79% | 81% |
| **New detector**: right when it names one | 92% | 91% | 89% |
| Audio distance, dry clip to re-render | 2.57 to 0.40 dB | 3.05 to 0.46 dB | 2.55 to 0.26 dB |

The old detector was told how many effects to name, because it cannot work that out. It has no
shelves and no saturation.

### By effect

Found, out of the clips that used it, with false alarms after the plus sign.

| Effect | Guitar | Vocals | Piano |
|---|---|---|---|
| highpass | 29 of 35 (+1) | 28 of 34 (+2) | 19 of 20 (+0) |
| low_shelf | 11 of 25 (+4) | 11 of 24 (+1) | 13 of 17 (+2) |
| peak_eq | 23 of 35 (+5) | 25 of 36 (+4) | 10 of 14 (+6) |
| high_shelf | 19 of 24 (+8) | 20 of 31 (+8) | 7 of 14 (+3) |
| lowpass | 10 of 15 (+1) | 12 of 14 (+1) | 4 of 8 (+0) |
| compressor | 23 of 31 (+1) | 29 of 31 (+3) | 16 of 18 (+2) |
| saturation | 16 of 17 (+0) | 18 of 18 (+0) | 13 of 13 (+0) |
| distortion | 14 of 16 (+1) | 12 of 13 (+0) | 5 of 5 (+0) |
| chorus | 11 of 15 (+0) | 12 of 17 (+0) | 2 of 4 (+0) |
| phaser | 9 of 15 (+0) | 8 of 14 (+0) | 2 of 3 (+0) |
| delay | 13 of 16 (+0) | 13 of 16 (+0) | 4 of 6 (+0) |
| reverb | 39 of 39 (+0) | 37 of 37 (+0) | 23 of 24 (+2) |
| gain | 10 of 11 (+0) | 8 of 11 (+3) | 7 of 8 (+0) |

### Setting errors

Same 0 to 1 scale as the compressor and reverb tables. A missed effect is scored as the
training median, so misses count against the result. An asterisk means it was not shown to beat always answering the median.
Only effects used in at least five clips are listed.

| Setting | Guitar: median, detector | Vocals: median, detector | Piano: median, detector |
|---|---|---|---|
| highpass cutoff_frequency_hz | 0.279, 0.151 | 0.274, 0.170 | 0.295, 0.101 |
| low_shelf cutoff_frequency_hz | 0.271, 0.225 * | 0.275, 0.250 * | 0.230, 0.153 * |
| low_shelf gain_db | 0.318, 0.199 | 0.312, 0.226 | 0.269, 0.087 |
| peak_eq cutoff_frequency_hz | 0.260, 0.119 | 0.262, 0.115 | 0.209, 0.118 |
| peak_eq gain_db | 0.282, 0.127 | 0.283, 0.132 | 0.245, 0.123 |
| peak_eq q | 0.276, 0.177 | 0.268, 0.189 | 0.268, 0.193 * |
| high_shelf cutoff_frequency_hz | 0.200, 0.081 | 0.224, 0.120 | 0.209, 0.151 |
| high_shelf gain_db | 0.348, 0.072 | 0.308, 0.099 | 0.333, 0.144 |
| lowpass cutoff_frequency_hz | 0.247, 0.205 * | 0.230, 0.149 * | 0.251, 0.166 * |
| compressor threshold_db | 0.193, 0.137 | 0.178, 0.107 | 0.149, 0.070 |
| compressor ratio | 0.261, 0.183 | 0.252, 0.169 | 0.231, 0.138 |
| compressor attack_ms | 0.267, 0.190 | 0.245, 0.145 | 0.255, 0.068 |
| compressor release_ms | 0.275, 0.172 | 0.280, 0.200 | 0.251, 0.139 |
| saturation drive_db | 0.236, 0.056 | 0.231, 0.033 | 0.294, 0.022 |
| distortion drive_db | 0.219, 0.070 | 0.238, 0.077 | 0.134, 0.007 |
| chorus rate_hz | 0.203, 0.069 | 0.204, 0.132 * | n/a |
| chorus depth | 0.255, 0.064 | 0.265, 0.102 | n/a |
| chorus mix | 0.219, 0.154 | 0.245, 0.174 * | n/a |
| phaser rate_hz | 0.261, 0.223 * | 0.276, 0.165 | n/a |
| phaser depth | 0.320, 0.248 * | 0.316, 0.167 | n/a |
| phaser feedback | 0.263, 0.268 * | 0.258, 0.206 * | n/a |
| phaser mix | 0.233, 0.206 * | 0.234, 0.260 * | n/a |
| delay delay_seconds | 0.240, 0.080 | 0.240, 0.111 * | 0.218, 0.083 |
| delay feedback | 0.219, 0.134 | 0.219, 0.145 | 0.289, 0.184 * |
| delay mix | 0.259, 0.118 | 0.259, 0.162 | 0.254, 0.153 * |
| reverb room_size | 0.250, 0.040 | 0.238, 0.046 | 0.286, 0.056 |
| reverb damping | 0.225, 0.058 | 0.226, 0.090 | 0.265, 0.081 |
| reverb wet_level | 0.256, 0.075 | 0.252, 0.084 | 0.191, 0.069 |
| reverb dry_level | 0.200, 0.088 | 0.206, 0.086 | 0.260, 0.063 |
| reverb width | 0.276, 0.020 | 0.282, 0.036 | 0.322, 0.042 |
| gain gain_db | 0.288, 0.098 | 0.288, 0.109 | 0.335, 0.038 |

Weak spots: low shelves are missed more often than not, phaser settings are mostly not
recovered, and a high shelf is the most common false alarm. Several misses are effects too
small to matter, such as a 1.1:1 compressor. The guitar numbers rest on two guitarists.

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
