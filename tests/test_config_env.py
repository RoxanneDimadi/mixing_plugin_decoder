"""Config and env variable name contracts."""

from __future__ import annotations

from pathlib import Path

from mixing_plugin_decoder.config import (
    ENV_FABFILTER_VST3_PATH,
    ENV_REPO_ROOT,
    ENV_WAVES_VST3_PATH,
    get_fabfilter_vst3_path,
    get_repo_root,
    get_waves_vst3_path,
    load_yaml,
)


def test_env_var_names_are_stable() -> None:
    assert ENV_WAVES_VST3_PATH == "WAVES_VST3_PATH"
    assert ENV_FABFILTER_VST3_PATH == "FABFILTER_VST3_PATH"
    assert ENV_REPO_ROOT == "MPD_REPO_ROOT"


def test_vst_paths_read_from_env(monkeypatch, tmp_path: Path) -> None:
    waves = tmp_path / "waves.vst3"
    fab = tmp_path / "fab.vst3"
    waves.write_text("x", encoding="utf-8")
    fab.write_text("x", encoding="utf-8")
    monkeypatch.setenv(ENV_WAVES_VST3_PATH, str(waves))
    monkeypatch.setenv(ENV_FABFILTER_VST3_PATH, str(fab))
    assert get_waves_vst3_path() == waves
    assert get_fabfilter_vst3_path() == fab


def test_missing_env_returns_none(monkeypatch) -> None:
    monkeypatch.delenv(ENV_WAVES_VST3_PATH, raising=False)
    monkeypatch.delenv(ENV_FABFILTER_VST3_PATH, raising=False)
    monkeypatch.delenv(ENV_REPO_ROOT, raising=False)
    assert get_waves_vst3_path() is None
    assert get_fabfilter_vst3_path() is None
    assert get_repo_root() is None


def test_repo_root_from_env(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv(ENV_REPO_ROOT, str(tmp_path))
    assert get_repo_root() == tmp_path


def test_yaml_configs_load() -> None:
    root = Path(__file__).resolve().parents[1] / "configs"
    for name in [
        "default.yaml",
        "plugins_pedalboard.yaml",
        "plugins_waves.yaml",
        "plugins_fabfilter.yaml",
        "ito.yaml",
        "regressor.yaml",
    ]:
        data = load_yaml(root / name)
        assert isinstance(data, dict)


def test_plugin_yaml_env_var_names() -> None:
    root = Path(__file__).resolve().parents[1] / "configs"
    waves = load_yaml(root / "plugins_waves.yaml")
    fab = load_yaml(root / "plugins_fabfilter.yaml")
    assert waves["env_var"] == "WAVES_VST3_PATH"
    assert fab["env_var"] == "FABFILTER_VST3_PATH"
