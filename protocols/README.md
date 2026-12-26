# Evaluation protocols

Fixed clip lists for reproducible offline evaluation (VoxEffects-style).

| File | Purpose |
|------|---------|
| `synthetic_smoke.csv` | Deterministic test tones for reproducibility checks (not for accuracy) |

Columns: `song_id`, `clip_id`, `kind`, `seed`, `seconds`.

Batch tools should read these instead of inventing new random seeds ad hoc.
