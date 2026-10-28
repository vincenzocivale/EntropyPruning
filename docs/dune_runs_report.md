# dune runs report

Runs executed on **dune** (4x A100-40GB + 2x L40S, shared with other users at 90-100% utilisation) by the dune
runner, one GPU at a time. **Accuracy metrics only: no latency/throughput/energy number from dune is valid.**
Data were staged under `/deck/users/vcivale/EAF_stage/<phase>/data` and deleted after verified copy-back.

Common caveats
- `spider_*` THUNDER datasets: SPIDER<->HISTAI overlap is likely but uncountable (docs/phase0_report.md 0.4,
  verdict "undeterminable"); SPIDER train/test also share slides. Every table also reports THUNDER-11 (without
  `spider_*`) as the pre-specified sensitivity analysis.
- EAF validation split is already case-grouped (phase0_report 0.5): new trainings use the frozen default split.

## D1 -- THUNDER with existing checkpoints (status: RUNNING, results to be appended)

- Registry: `tile_baselines_thunder_conch15` (full, rand_tok_k15_s{0,1,2}, cls_topk_k15, tome_k15, evit_k15, ats_k15),
  `tile_distill_ablation_thunder_conch15` (nolora_k{05,10,15,20,30}, lora_k{10,15,20}), `tile_eval_thunder_virchow2`
  (full, final), `tile_small_fm_thunder` (phikon, phikon2, kaiko_vits16, ctranspath, gigapath_flash); baselines in
  `configs/registry/baselines.toml` (`tile_rand_tok`, `tile_cls_topk`, `tile_evit`, `tile_tome`, `tile_ats`, `tile_small_fm`).
- Code: working tree of `feat/wsi-tile-attention-forecaster` @ a3cb26004bb9 (dirty, ~85 changed/untracked files from
  other sessions; snapshot list in `$EAF_WSI_ROOT/logs/dune_runner/code_snapshot_D1.txt`) + new files
  `src/models/tile/token_baselines.py`, `src/evaluation/tile_probe_suite.py`,
  `scripts/evaluation/{extract,evaluate}_tile_thunder_arms.py`, tests `tests/models/test_tile_token_baselines.py`,
  `tests/evaluation/test_tile_probe_suite.py` (26 CPU tests pass on dune and hal).
- Env: dune `eaf_dune` (python 3.11, torch 2.5.1+cu124, timm 1.0.20, peft 0.10.0, transformers 4.48.3,
  scikit-learn 1.8.0, numpy 2.4.3, thunder-bench 0.2.2 byte-identical to hal's) = hal `eaf_env` runtime versions.
- Protocol: identical to `tile_eval_thunder_conch15` (official THUNDER splits, StandardScaler + class-balanced
  LogisticRegression, C in {0.01,0.1,1,10} by val balanced accuracy, refit on train+val); plus THUNDER kNN,
  SimpleShot (official 1000 episodes/shot), ECE (M=5), paired test bootstrap (1000) vs Full, cosine/linear CKA vs Full.
  Sanity check: Full CONCH v1.5 reproduces the hal results exactly on bach/bracs (same C, BA, AUROC).
