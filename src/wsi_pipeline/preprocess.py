from __future__ import annotations

import os
import shlex
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from tqdm.auto import tqdm
from .numpy_store import convert_h5


@dataclass(frozen=True)
class TridentConfig:
    trident_repo: Path
    wsi_dir: Path
    job_dir: Path
    gpus: tuple[int, ...] = (0,)
    segmenter: str = "hest"
    mag: int = 20
    patch_size: int = 512
    overlap: int = 0
    custom_list_of_wsis: Path | None = None
    search_nested: bool = True
    remove_artifacts: bool = False
    remove_penmarks: bool = False
    temp_dir: Path | None = None
    max_workers: int | None = None
    convert_numpy: bool = True
    clear_dead_locks: bool = False
    dead_lock_max_age_hours: float | None = None


def _base_command(config: TridentConfig) -> list[str]:
    command = [
        # NOT the bare name "python": under nohup/setsid/cron without ``conda activate`` it resolves to the base
        # interpreter (no openslide/torch) and TRIDENT dies at import within seconds (Valentino-BRAF, 2026-10-17).
        sys.executable,
        str(config.trident_repo / "run_batch_of_slides.py"),
        "--wsi_dir",
        str(config.wsi_dir),
        "--job_dir",
        str(config.job_dir),
        "--gpus",
        *[str(gpu) for gpu in config.gpus],
    ]
    if config.custom_list_of_wsis is not None:
        command += ["--custom_list_of_wsis", str(config.custom_list_of_wsis)]
    if config.search_nested:
        command.append("--search_nested")
    if config.max_workers is not None:
        # TRIDENT defaults to a fraction of os.cpu_count(); on a large shared
        # server (e.g. 320 cores) that auto-scales to hundreds of ephemeral
        # worker processes per slide. Cap it explicitly to stay a good
        # multi-tenant citizen.
        command += ["--max_workers", str(config.max_workers)]
    if config.clear_dead_locks:
        command.append("--clear_dead_locks")
        if config.dead_lock_max_age_hours is not None:
            command += ["--dead_lock_max_age_hours", str(config.dead_lock_max_age_hours)]
    return command


def build_trident_commands(config: TridentConfig, stages: Sequence[str]) -> list[list[str]]:
    commands: list[list[str]] = []
    for stage in stages:
        command = _base_command(config) + ["--task", stage]
        if stage == "seg":
            command += ["--segmenter", config.segmenter]
            if config.remove_artifacts:
                command.append("--remove_artifacts")
            elif config.remove_penmarks:
                command.append("--remove_penmarks")
        elif stage == "coords":
            command += [
                "--mag",
                str(config.mag),
                "--patch_size",
                str(config.patch_size),
                "--overlap",
                str(config.overlap),
            ]
        else:
            raise ValueError(f"Unsupported preprocessing stage: {stage}")
        commands.append(command)
    return commands


def run_trident_preprocessing(config: TridentConfig, stages: Sequence[str], *, dry_run: bool = False) -> None:
    config.job_dir.mkdir(parents=True, exist_ok=True)
    default_temp_dir = config.job_dir / "tmp"
    # PyTorch multiprocessing creates AF_UNIX sockets below TMPDIR.  Their paths
    # are limited to roughly 108 bytes on Linux, so deeply nested job directories
    # need a shorter location.
    if config.temp_dir is not None:
        temp_dir = config.temp_dir
    elif len(str(default_temp_dir)) <= 70:
        temp_dir = default_temp_dir
    else:
        temp_dir = Path.cwd() / ".eaf-tmp"
    temp_dir.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment.update({"TMPDIR": str(temp_dir), "TMP": str(temp_dir), "TEMP": str(temp_dir)})
    # TRIDENT reads slides through OpenSlide in its own (spawned) processes: install the DICOM YBR_ICT colour fix there too
    # (a no-op for non-DICOM slides; see src/wsi_pipeline/dicom_sm.py and scripts/ops/openslide_dicom_fix/sitecustomize.py)
    repo_root = Path(__file__).resolve().parents[2]
    environment["PYTHONPATH"] = os.pathsep.join(
        [str(repo_root / "scripts" / "ops" / "openslide_dicom_fix"), str(repo_root)]
        + ([environment["PYTHONPATH"]] if environment.get("PYTHONPATH") else []))
    commands = build_trident_commands(config, stages)
    for command in tqdm(commands, desc="TRIDENT stages", unit="stage"):
        printable = shlex.join(command)
        print(f"[eaf-wsi] {printable}", flush=True)
        if not dry_run:
            subprocess.run(command, cwd=config.trident_repo, env=environment, check=True)
    if not dry_run and config.convert_numpy and "coords" in stages:
        for path in tqdm(sorted(config.job_dir.rglob("*.h5")), desc="TRIDENT NumPy conversion", unit="file"):
            convert_h5(path)
