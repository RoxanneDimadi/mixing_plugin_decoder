"""RQ3: blind listening test protocol (placeholder for human results)."""

from __future__ import annotations

from typing import Any


def listening_protocol() -> dict[str, Any]:
    """Document the intended MUSHRA-style protocol; results filled by humans."""
    return {
        "method": "MUSHRA-inspired blind comparison",
        "scale": "0–100 perceived similarity to target",
        "conditions": [
            "hidden_reference_target",
            "anchor_dry",
            "ito_cmaes",
            "ito_optuna",
            "regressor",
            "random_search",
        ],
        "instructions": [
            "Present dry, target, and re-renders with randomized labels.",
            "Listeners rate similarity of each candidate to the target.",
            "Collect at least 8 listeners and report mean ± 95% CI.",
        ],
        "results_placeholder": [],
        "notes": "Populate docs/RESULTS.md RQ3 table after the listening session.",
    }
