"""Tests for strict YAML config loading and validation."""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from bd04.common import config

CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs"
EXPECTED_CONFIGS = [
    "hw_source.yaml",
    "hw_target.yaml",
    "features.yaml",
    "hintsets.yaml",
    "workloads.yaml",
    "model.yaml",
    "experiments.yaml",
]


@pytest.mark.parametrize("filename", EXPECTED_CONFIGS)
def test_all_seven_configs_load(filename: str) -> None:
    cfg = config.load(CONFIG_DIR / filename)
    assert isinstance(cfg, dict)
    assert len(cfg) > 0


def test_rejects_unknown_top_level_key(tmp_path: Path) -> None:
    data = yaml.safe_load((CONFIG_DIR / "experiments.yaml").read_text(encoding="utf-8"))
    data["unexpected_key"] = 123
    bad = tmp_path / "experiments.yaml"
    bad.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(config.ConfigError, match="unknown key"):
        config.load(bad)


def test_rejects_missing_top_level_key(tmp_path: Path) -> None:
    data = yaml.safe_load((CONFIG_DIR / "experiments.yaml").read_text(encoding="utf-8"))
    del data["seed"]
    bad = tmp_path / "experiments.yaml"
    bad.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(config.ConfigError, match="missing required key"):
        config.load(bad)


def test_rejects_unknown_nested_key_in_hw(tmp_path: Path) -> None:
    data = yaml.safe_load((CONFIG_DIR / "hw_source.yaml").read_text(encoding="utf-8"))
    data["storage"]["bogus"] = True
    bad = tmp_path / "hw_source.yaml"
    bad.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(config.ConfigError, match="unknown key"):
        config.load(bad)


def test_rejects_local_run_mode(tmp_path: Path) -> None:
    data = yaml.safe_load((CONFIG_DIR / "hw_source.yaml").read_text(encoding="utf-8"))
    data["run_mode"] = "local"
    bad = tmp_path / "hw_source.yaml"
    bad.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(config.ConfigError, match="run_mode"):
        config.load(bad)


def test_emit_env_source_s1() -> None:
    cfg = config.load(CONFIG_DIR / "hw_source.yaml")
    env = config.emit_env(cfg, "S1")
    assert env["BD04_HW_ID"] == "source"
    assert env["BD04_NUM_EXECUTORS"] == "2"
    assert env["BD04_CORES_PER_EXECUTOR"] == "4"
    assert env["BD04_EXECUTOR_MEMORY_GB"] == "8"
    assert env["BD04_SHUFFLE_PARTITIONS"] == "64"
    # mem_limit = executor_memory + 1.5 GB = 9.5 GB = 9728m
    assert env["BD04_WORKER_MEM_LIMIT"] == "9728m"
