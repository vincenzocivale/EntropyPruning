"""Append the A3 arm D representation to configs/registry/representations.toml (idempotent), sha256 of the final best.pt."""
import hashlib
import json
import os
import sys

os.chdir("/data2/home/vcivale/projects/imaging/EAF")
W = "/data2/home/vcivale/data/WSI"
NAME = "a3_armD_clstopk_src01_keep15"
REL = "checkpoints/wsi_eaf/distillation/wsi_factorial_armD_conch15_titan/clstopk_src01_keep15/seed_42/best.pt"
path = "configs/registry/representations.toml"
s = open(path).read()
if f"[representations.{NAME}]" in s:
    print("already registered")
    sys.exit(0)
h = hashlib.sha256()
with open(f"{W}/{REL}", "rb") as fh:
    for chunk in iter(lambda: fh.read(1 << 24), b""):
        h.update(chunk)
summ = f"{W}/results/wsi_eaf/distillation/wsi_factorial_armD_conch15_titan/clstopk_src01_keep15/seed_42/summary.json"
best = {}
if os.path.exists(summ):
    d = json.load(open(summ))
    best = {k: d.get(k) for k in ("best_epoch", "best_val_loss")}
s += f'''
# A3 factorial arm D (2026-10-27): eaf_final recipe with the forecaster replaced by the block-1 CLS attention of the
# LoRA TITAN itself (selector=cls_topk, recorded in the checkpoint args). Ablation only, never a selection candidate.
[representations.{NAME}]
condition = "EE"
tile_backbone = "conch_v15"
tile_source_layer = 2
tile_keep_ratio = 0.15
tile_eaf_experiment_id = "tile_joint_source_keep_conch15"
tile_eaf_variant_id = "src02_keep15"
tile_eaf_checkpoint = "checkpoints/frozen/conch15_titan/tile_eaf/src02_keep15/best.pt"
tile_eaf_checkpoint_sha256 = "f5144983030a28a94dc3638ad3d6096c3a97a80a7c24eaf7a2504c534065b13b"
wsi_backbone = "titan"
wsi_source_layer = 1
wsi_keep_ratio = 0.15
wsi_eaf_experiment_id = "wsi_factorial_armD_conch15_titan"
wsi_eaf_variant_id = "clstopk_src01_keep15"
wsi_eaf_checkpoint = "{REL}"
wsi_eaf_checkpoint_sha256 = "{h.hexdigest()}"
training_dataset = "histai_core_v1"
seed = 42
wsi_trained_with_tile_variant_id = "src02_keep15"
eval_run_provenance = []
notes = "A3 arm D ablation. HISTAI val summary: {json.dumps(best).replace('"', "'")}"
'''
open(path, "w").write(s)
print("registered", NAME, h.hexdigest())
