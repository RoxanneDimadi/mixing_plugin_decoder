"""Repo hygiene: no secrets templates, docs present."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_no_env_example() -> None:
    assert not (ROOT / ".env.example").exists()


def test_docs_present() -> None:
    for rel in [
        "README.md",
        "docs/SETUP.md",
        "docs/RESULTS.md",
        "docs/MODEL_CARD.md",
        "docs/DATASET_CARD.md",
        "docs/REPRODUCIBILITY.md",
        "protocols/synthetic_smoke.csv",
    ]:
        assert (ROOT / rel).is_file()


def test_readme_links_setup_near_top() -> None:
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    head = "\n".join(text.splitlines()[:25])
    assert "docs/SETUP.md" in head


def test_setup_documents_waves_and_fabfilter_env_vars() -> None:
    text = (ROOT / "docs/SETUP.md").read_text(encoding="utf-8")
    assert "WAVES_VST3_PATH" in text
    assert "FABFILTER_VST3_PATH" in text
    assert ".env.example" not in text or "no `.env.example`" in text.lower() or "Do **not**" in text
