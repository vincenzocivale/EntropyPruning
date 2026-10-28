#!/usr/bin/env python3
"""dune runner -- detached multi-GPU scheduler for phase D1 (THUNDER evaluation arms). RUNS ON DUNE ONLY.

Task graph (all idempotent, each with a log and a done marker under <stage>/sched/):

  extract:<model>:<dataset>   GPU   scripts/evaluation/extract_tile_thunder_arms.py (one dataset per process;
                                    the extractor itself skips datasets whose <emb>/<dataset>/DONE exists)
  probe:<model>:<dataset>     CPU   evaluate_tile_thunder_arms.py --score-only (linear probe, kNN, SimpleShot,
                                    calibration, bootstrap, fidelity) -> per-unit scratch cache
  publish:<experiment>[:<m>]  CPU   evaluate_tile_thunder_arms.py over all datasets -> canonical results under
                                    <stage>/wsi_root/results/tile_eaf/evaluation/<experiment>/<variant>/seed_42
  aggregate                   CPU   flat summary tables + D1_DONE

GPU policy: at most ``max_gpu_tasks`` concurrent GPU tasks; a task is launched on the GPU with the most free
memory that has at least its requirement and hosts none of our tasks (unless free >= ``ample_free_gb``); never
more than ``max_gpus_used`` distinct GPUs. Failed tasks (non-zero exit, CUDA error) are retried after a back-off on
another GPU, up to ``max_retries``; then marked failed and the rest continues. Other users' processes are never
touched. The scheduler never deletes anything.

Control (files in <stage>/sched/):
  progress.json      machine-readable state (written every poll)
  STOP               graceful stop: launch nothing new, exit when running tasks end
  scheduler.lock     flock: a second scheduler exits immediately
Restart is safe: done markers are skipped; tasks whose pid file points to a live process are adopted.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

DATASETS_BY_SIZE = [  # largest first (load balancing); images = train+val+test
    ("wilds", 422394), ("esca", 367329), ("patch_camelyon", 327680), ("tcga_tils", 304097), ("tcga_uniform", 271710),
    ("spider_skin", 159854), ("crc", 107180), ("spider_breast", 92892), ("spider_thorax", 78307),
    ("spider_colorectal", 77182), ("tcga_crc_msi", 51918), ("ccrcc", 27169), ("bracs", 4539), ("break_his", 1471),
    ("bach", 400),
]
IMAGES = dict(DATASETS_BY_SIZE)
SMALL_FMS = ["phikon", "kaiko_vits16", "ctranspath", "gigapath_flash", "phikon2"]


def conch_arm_args(ck: str) -> list[str]:
    d = f"{ck}/distillation/tile_joint_source_keep_conch15"
    arms = ["rand_tok_k15_s0:random:0.15:0", "rand_tok_k15_s1:random:0.15:1", "rand_tok_k15_s2:random:0.15:2",
            "cls_topk_k15:cls_topk:0.15", "tome_k15:tome:0.15", "evit_k15:evit:0.15", "ats_k15:ats:0.15",
            "nolora_k05:eaf:0.05", "nolora_k10:eaf:0.10", "nolora_k15:eaf:0.15", "nolora_k20:eaf:0.20",
            "nolora_k30:eaf:0.30"]
    out = ["--kind", "pruned", "--pruned-checkpoint", f"{d}/src02_keep15/seed_42/best.pt",
           "--forecaster-checkpoint", f"{ck}/conch_v15/conch_v15_src02/best_conch_v15_src02.pt", "--group-arms",
           "--max-group-rows", "384"]
    for a in arms:
        out += ["--arm", a]
    for name, k, v in (("lora_k10", "0.10", "src02_keep10"), ("lora_k15", "0.15", "src02_keep15"),
                       ("lora_k20", "0.20", "src02_keep20")):
        out += ["--lora-arm", f"{name}:{k}:{d}/{v}/seed_42/best.pt"]
    return out


CONCH_VARIANTS = {
    "tile_baselines_thunder_conch15": ["full", "rand_tok_k15_s0", "rand_tok_k15_s1", "rand_tok_k15_s2",
                                       "cls_topk_k15", "tome_k15", "evit_k15", "ats_k15"],
    "tile_distill_ablation_thunder_conch15": ["nolora_k05", "nolora_k10", "nolora_k15", "nolora_k20", "nolora_k30",
                                              "lora_k10", "lora_k15", "lora_k20"],
}


@dataclass
class Task:
    name: str
    kind: str  # gpu | cpu
    cmd: list[str]
    deps: list[str] = field(default_factory=list)
    mem_gb: float = 0.0
    threads: int = 1
    images: int = 0
    model: str = ""
    dataset: str = ""
    priority: int = 0
    done_check: str | None = None  # extra file that must exist for success


class Scheduler:
    def __init__(self, cfg: dict) -> None:
        self.cfg = cfg
        self.stage = Path(cfg["stage"])
        self.sched = self.stage / "sched"
        for sub in ("logs", "done", "pids", "failed"):
            (self.sched / sub).mkdir(parents=True, exist_ok=True)
        self.tasks: dict[str, Task] = {}
        self.running: dict[str, dict] = {}
        self.failures: dict[str, int] = {}
        self.backoff_until: dict[str, float] = {}
        self.last_gpu_failed: dict[str, int] = {}
        self.started = time.time()
        self.build()

    # ---- task graph ------------------------------------------------------------------------------------------
    def env_prefix(self) -> list[str]:
        return ["bash", "-c", f"source {self.cfg['env_file']} && cd {self.cfg['code']} && exec \"$@\"", "task"]

    def build(self) -> None:
        c = self.cfg
        py, ex, ev = c["python"], "scripts/evaluation/extract_tile_thunder_arms.py", "scripts/evaluation/evaluate_tile_thunder_arms.py"
        ph, base, ck = c["phase_dir"], c["base"], c["ckpt"]
        limit = c.get("datasets")
        datasets = [d for d, _ in DATASETS_BY_SIZE if not limit or d in limit]
        models = [("conch15", 9.0, 32), ("virchow2", 8.0, 48)] + [(m, 5.0, 96) for m in SMALL_FMS]
        if c.get("models"):
            models = [m for m in models if m[0] in c["models"]]
        prio = 0
        for model, mem, bs in models:
            prio += 100
            for d in datasets:
                if model == "conch15":
                    margs = conch_arm_args(ck)
                elif model == "virchow2":
                    v = f"{ck}/distillation/tile_joint_source_keep_virchow2/src02_keep15/seed_42/best.pt"
                    margs = ["--kind", "pruned", "--pruned-checkpoint", v, "--forecaster-checkpoint",
                             f"{ck}/forecaster/tile_forecaster_virchow2/src02/seed_42/best.pt", "--lora-arm", f"final:0.15:{v}"]
                else:
                    margs = ["--kind", "plain", "--plain-model", model]
                emb = f"{ph}/emb/{model}"
                cmd = self.env_prefix() + [py, "-W", "ignore", ex, *margs, "--base-data-folder", base, "--dataset", d,
                                           "--out-dir", emb, "--batch-size", str(c.get("batch", {}).get(model, bs)),
                                           "--num-workers", str(c.get("num_workers", 10))]
                self.add(Task(f"extract:{model}:{d}", "gpu", cmd, mem_gb=mem, images=IMAGES[d], model=model, dataset=d,
                              priority=prio - IMAGES[d] / 1e6, done_check=f"{emb}/{d}/DONE"))
                # CPU probe (scoring units only)
                if model == "conch15":
                    var = [f"--variant={a}={a}" for vs in CONCH_VARIANTS.values() for a in vs]
                    pargs = [f"--experiment-id=tile_baselines_thunder_conch15", *var, "--emb-dir", emb,
                             "--scratch", f"{ph}/eval_scratch/conch15"]
                    deps = [f"extract:conch15:{d}"]
                elif model == "virchow2":
                    pargs = ["--experiment-id=tile_eval_thunder_virchow2", "--variant=full=full", "--variant=final=final",
                             "--emb-dir", emb, "--scratch", f"{ph}/eval_scratch/virchow2"]
                    deps = [f"extract:virchow2:{d}"]
                else:
                    pargs = ["--experiment-id=tile_small_fm_thunder", f"--variant={model}={model}", "--emb-dir", emb,
                             "--scratch", f"{ph}/eval_scratch/{model}", "--reference-emb-dir", f"{ph}/emb/conch15",
                             "--reference-scratch", f"{ph}/eval_scratch/conch15", "--model-name", model]
                    deps = [f"extract:{model}:{d}", f"probe:conch15:{d}"]
                jobs, thr = c.get("probe_jobs", 4), c.get("probe_threads", 2)
                pcmd = self.env_prefix() + ["env", "CUDA_VISIBLE_DEVICES=", py, "-W", "ignore", ev, *pargs,
                                            "--base-data-folder", base, "--dataset", d, "--jobs", str(jobs),
                                            "--threads", str(thr), "--score-only"]
                self.add(Task(f"probe:{model}:{d}", "cpu", pcmd, deps=deps, threads=jobs * thr, model=model,
                              dataset=d, priority=prio + 50))
        # publish (canonical outputs, all datasets at once; scoring units are cached)
        ds_args = [x for d in datasets for x in ("--dataset", d)]
        jobs, thr = c.get("probe_jobs", 4), c.get("probe_threads", 2)
        common = ["--base-data-folder", base, "--jobs", str(jobs), "--threads", str(thr), *ds_args]
        names = [m for m, _, _ in models]
        if "conch15" in names:
            for exp, vs in CONCH_VARIANTS.items():
                cmd = self.env_prefix() + ["env", "CUDA_VISIBLE_DEVICES=", py, "-W", "ignore", ev, f"--experiment-id={exp}",
                                           *[f"--variant={v}={v}" for v in vs], "--emb-dir", f"{ph}/emb/conch15",
                                           "--scratch", f"{ph}/eval_scratch/conch15", *common]
                self.add(Task(f"publish:{exp}", "cpu", cmd, deps=[f"probe:conch15:{d}" for d in datasets],
                              threads=jobs * thr, priority=10_000))
        if "virchow2" in names:
            cmd = self.env_prefix() + ["env", "CUDA_VISIBLE_DEVICES=", py, "-W", "ignore", ev,
                                       "--experiment-id=tile_eval_thunder_virchow2", "--variant=full=full",
                                       "--variant=final=final", "--emb-dir", f"{ph}/emb/virchow2", "--scratch",
                                       f"{ph}/eval_scratch/virchow2", *common]
            self.add(Task("publish:tile_eval_thunder_virchow2", "cpu", cmd,
                          deps=[f"probe:virchow2:{d}" for d in datasets], threads=jobs * thr, priority=10_000))
        for m in names:
            if m in SMALL_FMS:
                cmd = self.env_prefix() + ["env", "CUDA_VISIBLE_DEVICES=", py, "-W", "ignore", ev,
                                           "--experiment-id=tile_small_fm_thunder", f"--variant={m}={m}", "--emb-dir",
                                           f"{ph}/emb/{m}", "--scratch", f"{ph}/eval_scratch/{m}", "--reference-emb-dir",
                                           f"{ph}/emb/conch15", "--reference-scratch", f"{ph}/eval_scratch/conch15",
                                           "--model-name", m, *common]
                self.add(Task(f"publish:tile_small_fm_thunder:{m}", "cpu", cmd,
                              deps=[f"probe:{m}:{d}" for d in datasets], threads=jobs * thr, priority=10_000))
        pubs = [t for t in self.tasks if t.startswith("publish:")]
        cmd = self.env_prefix() + [py, f"{ph}/summarize_d1.py", f"{ph}/wsi_root/results", f"{ph}/summary_tables"]
        self.add(Task("aggregate", "cpu", cmd, deps=pubs, threads=1, priority=20_000))

    def add(self, task: Task) -> None:
        self.tasks[task.name] = task

    # ---- state -----------------------------------------------------------------------------------------------
    def fname(self, name: str) -> str:
        return name.replace(":", "__")

    def is_done(self, name: str) -> bool:
        return (self.sched / "done" / f"{self.fname(name)}.done").exists()

    def is_failed(self, name: str) -> bool:
        return (self.sched / "failed" / f"{self.fname(name)}.failed").exists()

    def blocked_by_legacy(self, task: Task) -> bool:
        """Datasets a pre-scheduler extraction process (cfg legacy) is writing are off-limits until it is gone."""
        leg = self.cfg.get("legacy")
        if not leg or task.kind != "gpu" or task.model != leg["model"]:
            return False
        alive = any(_pid_alive(p, leg.get("cmd_substr", "")) for p in leg["pids"])
        if not alive:
            return False
        if task.dataset in leg["datasets"]:
            return True
        return False

    def legacy_alive(self) -> bool:
        leg = self.cfg.get("legacy")
        return bool(leg) and any(_pid_alive(p, leg.get("cmd_substr", "")) for p in leg["pids"])

    def legacy_handover(self) -> None:
        """When the legacy process finished its current dataset, stop it (it would start the next one)."""
        leg = self.cfg.get("legacy")
        if not leg:
            return
        alive = [p for p in leg["pids"] if _pid_alive(p, leg.get("cmd_substr", ""))]
        if not alive:
            return
        current = leg["datasets"][0]
        if Path(f"{self.cfg['phase_dir']}/emb/{leg['model']}/{current}/DONE").exists():
            for p in alive:
                self.log(f"legacy handover: {current} DONE -> SIGTERM legacy pid {p}")
                try:
                    os.kill(p, signal.SIGTERM)
                except ProcessLookupError:
                    pass
            # its partial next dataset (no DONE) is simply recomputed by our own task later

    def adopt(self) -> None:
        for pidfile in (self.sched / "pids").glob("*.pid"):
            info = json.loads(pidfile.read_text())
            name = info["name"]
            if name in self.tasks and _pid_alive(info["pid"], "") and not self.is_done(name):
                info["adopted"] = True
                self.running[name] = info
                self.log(f"adopted running task {name} pid={info['pid']} gpu={info.get('gpu')}")
            else:
                pidfile.unlink(missing_ok=True)

    def log(self, msg: str) -> None:
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)

    # ---- GPU selection ----------------------------------------------------------------------------------------
    def gpu_free(self) -> dict[int, float]:
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=60).stdout
            return {int(a): float(b) / 1024 for a, b in (l.split(",") for l in out.strip().splitlines())}
        except Exception as exc:  # noqa: BLE001
            self.log(f"nvidia-smi failed: {exc}")
            return {}

    def pick_gpu(self, task: Task) -> int | None:
        free = self.gpu_free()
        ours: dict[int, int] = {}
        for info in self.running.values():
            if info.get("gpu") is not None:
                ours[info["gpu"]] = ours.get(info["gpu"], 0) + 1
        if self.legacy_alive():
            g = self.cfg["legacy"].get("gpu")
            if g is not None:
                ours[int(g)] = ours.get(int(g), 0) + 1
        allowed = [int(g) for g in self.cfg.get("gpus", sorted(free))]
        cands = []
        for g, f in free.items():
            if g not in allowed or f < task.mem_gb:
                continue
            if ours.get(g) and f < self.cfg.get("ample_free_gb", 20.0):
                continue
            if not ours.get(g) and len(ours) >= self.cfg.get("max_gpus_used", 4):
                continue
            penalty = 1 if self.last_gpu_failed.get(task.name) == g else 0
            cands.append((penalty, -f, g))
        return sorted(cands)[0][2] if cands else None

    # ---- main loop --------------------------------------------------------------------------------------------
    def ready(self, task: Task) -> bool:
        if self.is_done(task.name) or self.is_failed(task.name) or task.name in self.running:
            return False
        if time.time() < self.backoff_until.get(task.name, 0):
            return False
        if self.blocked_by_legacy(task):
            return False
        return all(self.is_done(d) for d in task.deps if d in self.tasks)

    def launch(self, task: Task, gpu: int | None) -> None:
        logf = self.sched / "logs" / f"{self.fname(task.name)}.log"
        env = dict(os.environ)
        cmd = list(task.cmd)
        if gpu is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        with open(logf, "a") as fh:
            fh.write(f"\n===== launch {time.strftime('%F %T')} gpu={gpu} attempt={self.failures.get(task.name, 0) + 1}\n")
            fh.flush()
            proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        info = {"name": task.name, "pid": proc.pid, "gpu": gpu, "start": time.time(), "log": str(logf)}
        self.running[task.name] = info | {"proc": proc}
        (self.sched / "pids" / f"{self.fname(task.name)}.pid").write_text(json.dumps(info))
        self.log(f"launch {task.name} pid={proc.pid} gpu={gpu}")

    def reap(self) -> None:
        for name, info in list(self.running.items()):
            proc = info.get("proc")
            if proc is not None:
                rc = proc.poll()
                if rc is None:
                    continue
            else:  # adopted: no exit code, judge by markers
                if _pid_alive(info["pid"], ""):
                    continue
                rc = 0
            task = self.tasks[name]
            ok = rc == 0 and (task.done_check is None or Path(task.done_check).exists())
            (self.sched / "pids" / f"{self.fname(name)}.pid").unlink(missing_ok=True)
            del self.running[name]
            if ok:
                (self.sched / "done" / f"{self.fname(name)}.done").write_text(
                    json.dumps({"end": time.time(), "start": info["start"], "gpu": info.get("gpu")}))
                self.log(f"done {name} ({(time.time() - info['start']) / 60:.1f} min)")
            else:
                n = self.failures.get(name, 0) + 1
                self.failures[name] = n
                self.last_gpu_failed[name] = info.get("gpu")
                if n >= self.cfg.get("max_retries", 3):
                    (self.sched / "failed" / f"{self.fname(name)}.failed").write_text(f"rc={rc} attempts={n}\n")
                    self.log(f"FAILED {name} rc={rc} after {n} attempts (giving up)")
                else:
                    self.backoff_until[name] = time.time() + self.cfg.get("backoff_s", 600) * n
                    self.log(f"failed {name} rc={rc} attempt {n}; retry after back-off")

    def schedule(self) -> None:
        if (self.sched / "STOP").exists():
            return
        gpu_running = sum(1 for n in self.running if self.tasks[n].kind == "gpu") + (1 if self.legacy_alive() else 0)
        cpu_threads = sum(self.tasks[n].threads for n in self.running if self.tasks[n].kind == "cpu")
        for task in sorted(self.tasks.values(), key=lambda t: t.priority):
            if not self.ready(task):
                continue
            if task.kind == "gpu" and task.done_check and Path(task.done_check).exists():
                # outputs already complete (earlier run / legacy process): record without relaunching
                (self.sched / "done" / f"{self.fname(task.name)}.done").write_text(json.dumps({"preexisting": True}))
                self.log(f"done {task.name} (outputs already present)")
                continue
            if task.kind == "gpu":
                if gpu_running >= self.cfg.get("max_gpu_tasks", 3):
                    continue
                gpu = self.pick_gpu(task)
                if gpu is None:
                    continue
                self.launch(task, gpu)
                gpu_running += 1
                time.sleep(20)  # let the model allocate before measuring free memory again
            else:
                if cpu_threads + task.threads > self.cfg.get("max_cpu_threads", 32):
                    continue
                self.launch(task, None)
                cpu_threads += task.threads

    def progress(self) -> dict:
        state = {}
        for name, t in self.tasks.items():
            if self.is_done(name):
                s = "done"
            elif self.is_failed(name):
                s = "failed"
            elif name in self.running:
                s = "running"
            elif self.blocked_by_legacy(t) or (t.done_check and Path(t.done_check).exists()):
                s = "legacy"
            else:
                s = "queued"
            state[name] = s
        running = []
        rate_by_model: dict[str, list[float]] = {}
        for name, info in self.running.items():
            t = self.tasks[name]
            entry = {"task": name, "gpu": info.get("gpu"), "pid": info["pid"],
                     "minutes": round((time.time() - info["start"]) / 60, 1), "log": info["log"]}
            if t.kind == "gpu":
                seen, rate = _parse_progress(info["log"], t.images)
                entry |= {"images_done_est": seen, "img_per_s": rate}
                if rate:
                    rate_by_model.setdefault(t.model, []).append(rate)
            running.append(entry)
        # ETA: remaining images per model at the measured per-task rate, spread over max_gpu_tasks GPUs
        default_rate = {"conch15": 22.0, "virchow2": 60.0}
        remaining_s = 0.0
        for name, t in self.tasks.items():
            if t.kind != "gpu" or state[name] in ("done", "failed"):
                continue
            rate = (sum(rate_by_model.get(t.model, [])) / max(len(rate_by_model.get(t.model, [])), 1)) \
                if rate_by_model.get(t.model) else default_rate.get(t.model, 150.0)
            done_imgs = next((r.get("images_done_est", 0) for r in running if r["task"] == name), 0)
            remaining_s += max(t.images - done_imgs, 0) / max(rate, 1e-6)
        eta_h = remaining_s / 3600 / max(self.cfg.get("max_gpu_tasks", 3), 1)
        counts = {s: sum(1 for v in state.values() if v == s) for s in ("done", "running", "queued", "failed", "legacy")}
        if self.legacy_alive():
            leg = self.cfg["legacy"]
            seen, rate = _parse_progress(leg.get("log", ""), IMAGES.get(leg["datasets"][0], 0))
            running.append({"task": f"legacy:{leg['model']}:{leg['datasets'][0]}", "gpu": leg.get("gpu"),
                            "pid": leg["pids"][0], "images_done_est": seen, "img_per_s": rate, "log": leg.get("log")})
        return {"updated": time.strftime("%F %T"), "counts": counts, "running": running,
                "failed": [n for n, s in state.items() if s == "failed"],
                "gpu_assignment": {r["task"]: r["gpu"] for r in running if r["gpu"] is not None},
                "eta_gpu_hours_wallclock": round(eta_h, 2), "eta_note": "GPU extraction only, shared GPUs; probes "
                "and publish follow within ~1-3 h", "stop_file": str(self.sched / "STOP"), "tasks": state}

    def write_progress(self) -> dict:
        p = self.progress()
        tmp = self.sched / "progress.json.tmp"
        tmp.write_text(json.dumps(p, indent=1) + "\n")
        tmp.replace(self.sched / "progress.json")
        return p

    def run(self) -> int:
        self.adopt()
        poll = self.cfg.get("poll_s", 60)
        while True:
            self.legacy_handover()
            self.reap()
            self.schedule()
            p = self.write_progress()
            if not self.running:
                if (self.sched / "STOP").exists():
                    self.log("STOP file present and nothing running: exiting")
                    return 0
                remaining = [n for n, s in p["tasks"].items() if s in ("queued", "legacy")]
                if not remaining:
                    if self.is_done("aggregate"):
                        (self.stage / "D1_DONE").write_text(json.dumps(p["counts"]) + "\n")
                        self.log("all tasks finished: D1_DONE written")
                    else:
                        self.log(f"nothing runnable; failed={p['failed']}")
                    return 0
            time.sleep(poll)


def _pid_alive(pid: int, substr: str) -> bool:
    try:
        os.kill(int(pid), 0)
    except (ProcessLookupError, ValueError):
        return False
    except PermissionError:
        return False
    if substr:
        try:
            return substr in Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="ignore")
        except OSError:
            return False
    return True


_PROG = re.compile(r"(\w+)/(train|val|test): (\d+)/(\d+) \((\d+) img/s")


def _parse_progress(log: str, total: int) -> tuple[int, float]:
    try:
        text = Path(log).read_text(errors="ignore")[-20000:]
    except OSError:
        return 0, 0.0
    matches = _PROG.findall(text)
    if not matches:
        return 0, 0.0
    split_sizes: dict[str, int] = {}
    for _, split, seen, n, _ in matches:
        split_sizes[split] = int(n)
    _, split, seen, n, rate = matches[-1]
    order = ["train", "val", "test"]
    before = sum(split_sizes.get(s, 0) for s in order[: order.index(split)])
    return min(before + int(seen), total), float(rate)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--dry-run", action="store_true", help="print the task graph and exit")
    args = ap.parse_args()
    cfg = json.loads(args.config.read_text())
    sched_dir = Path(cfg["stage"]) / "sched"
    sched_dir.mkdir(parents=True, exist_ok=True)
    s = Scheduler(cfg)
    if args.dry_run:
        for t in sorted(s.tasks.values(), key=lambda t: t.priority):
            print(t.kind, t.name, "deps=", len(t.deps), "done=" if s.is_done(t.name) else "", t.images)
        return 0
    lock = open(sched_dir / "scheduler.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("another scheduler holds the lock; exiting", flush=True)
        return 1
    lock.write(f"{os.getpid()}\n")
    lock.flush()
    s.log(f"scheduler start pid={os.getpid()} config={args.config}")
    return s.run()


if __name__ == "__main__":
    raise SystemExit(main())
