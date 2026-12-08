# Evaluation protocols

Fixed clip lists for reproducible offline evaluation (VoxEffects-style).

| File | Purpose |
|------|---------|
| `synthetic_smoke.csv` | Deterministic synthetic dry clips for accuracy / reproducibility checks |

Columns: `song_id`, `clip_id`, `kind`, `seed`, `seconds`.

Batch tools should read these instead of inventing new random seeds ad hoc.
