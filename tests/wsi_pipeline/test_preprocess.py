from __future__ import annotations

import sys
from pathlib import Path

from src.wsi_pipeline.preprocess import TridentConfig, build_trident_commands


def _config(**kwargs) -> TridentConfig:
    return TridentConfig(trident_repo=Path("/opt/TRIDENT"), wsi_dir=Path("/w"), job_dir=Path("/j"), **kwargs)


def test_trident_runs_under_the_current_interpreter_not_path_python():
    # A detached launch (nohup/setsid) without ``conda activate`` must not pick the base ``python`` from PATH.
    for command in build_trident_commands(_config(), ("seg", "coords")):
        assert command[0] == sys.executable
        assert command[1] == "/opt/TRIDENT/run_batch_of_slides.py"


def test_trident_stage_arguments_unchanged():
    seg, coords = build_trident_commands(
        _config(segmenter="grandqc", mag=20, patch_size=512, overlap=0, max_workers=2, gpus=(-1,)), ("seg", "coords")
    )
    assert seg[2:] == ["--wsi_dir", "/w", "--job_dir", "/j", "--gpus", "-1", "--search_nested", "--max_workers", "2",
                       "--task", "seg", "--segmenter", "grandqc"]
    assert coords[coords.index("--task"):] == ["--task", "coords", "--mag", "20", "--patch_size", "512", "--overlap", "0"]
