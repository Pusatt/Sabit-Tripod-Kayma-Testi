import pytest

from m7lab.cli import main
from m7lab.config import ConfigError, load_config


def test_default_config_loads():
    cfg = load_config()
    assert cfg["camera"]["interval_s"] == 8.0
    assert cfg["centroid"]["half"] >= 3


def test_unknown_key_is_rejected(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text("centroid:\n  halff: 4\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="centroid.halff"):
        load_config(p)


def test_json_override(tmp_path):
    p = tmp_path / "c.json"
    p.write_text('{"centroid": {"half": 7}}', encoding="utf-8")
    assert load_config(p)["centroid"]["half"] == 7


def test_cli_reports_missing_config(capsys):
    assert main(["--config", "does_not_exist.yaml", "synth", "--quick"]) == 2
    assert "not found" in capsys.readouterr().err


def test_cli_missing_astap_is_clear(tmp_path, capsys):
    p = tmp_path / "c.yaml"
    p.write_text("solve:\n  astap: C:/nowhere/astap_cli.exe\n", encoding="utf-8")
    assert main(["--config", str(p), "solve", "--source", "jpg"]) == 2
    assert "ASTAP not found" in capsys.readouterr().err


def test_cli_rejects_bad_source():
    with pytest.raises(SystemExit):
        main(["analyze", "--source", "png"])
