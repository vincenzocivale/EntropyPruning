"""Suite-wide pytest options.

Tests marked ``real_execute`` dispatch real benchmark runs on ``$EAF_WSI_ROOT`` and
overwrite result files there, so they are skipped by default. Opt in with
``--run-real-execute`` or ``EAF_RUN_REAL_EXECUTE=1``.
"""
import os

import pytest


def pytest_addoption(parser):
    parser.addoption("--run-real-execute", action="store_true", default=False,
                     help="also run tests that execute real benchmarks and write into $EAF_WSI_ROOT/results")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--run-real-execute") or os.environ.get("EAF_RUN_REAL_EXECUTE") == "1":
        return
    skip = pytest.mark.skip(reason="real_execute: writes into $EAF_WSI_ROOT/results; use --run-real-execute")
    for item in items:
        if "real_execute" in item.keywords:
            item.add_marker(skip)
