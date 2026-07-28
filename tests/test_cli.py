from pathlib import Path

import pytest

from tumorseg.cli import build_parser, main

FIXTURE_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "ci_smoke.yaml"


def test_validate_data_on_fixture_dataset_succeeds():
    exit_code = main(["validate-data", "--config", str(FIXTURE_CONFIG)])
    assert exit_code == 0


def test_validate_data_missing_config_returns_error_code():
    exit_code = main(["validate-data", "--config", "does/not/exist.yaml"])
    assert exit_code == 1


def test_parser_requires_a_subcommand():
    parser = build_parser()

    with pytest.raises(SystemExit):
        parser.parse_args([])
