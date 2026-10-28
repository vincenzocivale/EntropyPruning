# CAMELYON16 / CAMELYON17

Status (2026-10-20): **downloading, not ready.** Not registered in
`configs/registry/datasets.toml` yet (that file had uncommitted changes from
another session when the download started; the proposed entries are in
Section 7 for whoever next edits the registry).

Purpose in the EAF paper (`docs/paper_plan.md`, Fig. 7 / gaps P1, P2):
slide-level metastasis detection, tumour-region retention vs keep ratio using
the expert polygon annotations, and lesion-size stratification
(macro / micro / ITC / negative).

## 1. Source

AWS Open Data registry, bucket `s3://camelyon-dataset` (region us-west-2),
anonymous access (`--no-sign-request`). It is the official mirror maintained
by the Radboudumc Computational Pathology Group. The same data is on
GigaScience GigaDB (doi:10.5524/100439) and is linked from
camelyon16.grand-challenge.org and camelyon17.grand-challenge.org. We use the S3
copy only: it is resumable and carries an official `checksums.md5` per dataset.

License: both `CAMELYON16/license.txt` and `CAMELYON17/license.txt` say
**CC0 1.0 Universal** ("CAMELYON16 data set is available under CC0"; same text
for 17). Cite the challenge papers: Ehteshami Bejnordi et al., JAMA 2017
(CAMELYON16); Bándi et al., IEEE TMI 2019 (CAMELYON17); Litjens et al.,
GigaScience 2018 (data descriptor).

## 2. Sizes (bucket listing, 2026-10-20)

| Prefix | Files | Size |
|---|---:|---:|
| CAMELYON16/images (`normal_*` 159, `tumor_*` 111, `test_*` 129; .tif) | 399 | 752.50 GB |
| CAMELYON16/annotations (ASAP XML) | 160 | 0.08 GB |
| CAMELYON16/masks (1=normal tissue, 2=tumour) | 399 | 9.41 GB |
| CAMELYON16/background_tissue (`*_tissue.tif`; not in checksums.md5) | 400 | 0.47 GB |
| CAMELYON16/evaluation (`reference.csv`, `evaluate.py`, `example.csv`) | 3 | <1 MB |
| CAMELYON16 README.md, license.txt, checksums.md5 | 3 | <1 MB |
| **CAMELYON16 total** | | **0.762 TB** |
| CAMELYON17/images (`patient_{000..199}_node_{0..4}.tif`) | 1000 | 2973.77 GB |
| CAMELYON17/annotations (ASAP XML) | 50 | <0.01 GB |
| CAMELYON17/masks | 50 | 2.39 GB |
| CAMELYON17/evaluation (`evaluate.py`, `example.csv`) | 2 | <1 MB |
| CAMELYON17 stages.csv, README.md, license.txt, checksums.md5 | 4 | <1 MB |
| **CAMELYON17 total** | | **2.976 TB** |
| **Grand total** | | **3.74 TB** |

That is under the 8 TB budget, so everything is downloaded, including the 500
CAMELYON17 test slides (patients 100-199). The bucket also has top-level
`annotations/ images/ masks/ evaluation/ background_tissue/` prefixes outside the
two dataset folders; they are not downloaded.

## 3. Layout

Each `raw/` is a 1:1 mirror of its bucket prefix, so `md5sum -c checksums.md5`
works in place. Following the repo's `<name>_v1` cache-key convention:

```
$EAF_WSI_ROOT/datasets/downstream/wsi_level/camelyon16_v1/raw/
    images/{normal,tumor,test}_NNN.tif     # 399 WSIs (generic BigTIFF, ASAP converter)
    annotations/{tumor,test}_NNN.xml       # 160 ASAP polygon files
    masks/*_mask.tif                       # 399 label masks
    background_tissue/*_tissue.tif         # 400 tissue masks
    evaluation/reference.csv               # image,type,class,center  (all 399 slides)
    evaluation/{evaluate.py,example.csv}
    checksums.md5  README.md  license.txt
$EAF_WSI_ROOT/datasets/downstream/wsi_level/camelyon17_v1/raw/
    images/patient_PPP_node_N.tif          # 1000 WSIs (100 patients train, 100 test)
    annotations/patient_PPP_node_N.xml     # 50 ASAP polygon files (10 per centre)
    masks/*_mask.tif                       # 100 masks (50 annotated + 50 negative)
    stages.csv                             # patient pN-stage + slide label
    evaluation/{evaluate.py,example.csv}
    checksums.md5  README.md  license.txt
$EAF_WSI_ROOT/logs/downloads/camelyon/
    download.log  sync_<phase>.log  launcher.out
    download.pid  phase  DONE|FAILED  download.lock
    aws_config                              # dedicated AWS CLI config (8 concurrent requests)
    s3_listing.txt                          # recursive bucket listing = expected sizes
    md5_<ds>_<ts>.txt                       # output of --md5 runs
    preflight/                              # READMEs/checksums fetched before the download
```

Future artifacts follow `docs/wsi_artifact_layout.md`: TRIDENT output under
`camelyon1{6,7}_v1/artifacts/trident/`, manifests under
`$EAF_WSI_ROOT/manifests/camelyon1{6,7}_v1/`, caches under
`caches/{tile_eaf,wsi_eaf}/camelyon1{6,7}_v1/`.

## 4. Download, resume, monitor

Scripts: `scripts/data/download_camelyon.sh` (downloader) and
`scripts/data/camelyon_download_status.sh` (monitor and md5 check).

- Phases, run in this order: (1) every non-image file of both datasets, (2) CAMELYON16
  images, (3) CAMELYON17 images. Each phase is an `aws s3 sync` that is
  retried up to 6 times with backoff. One sync runs at a time with
  `max_concurrent_requests = 8`, set in a dedicated `AWS_CONFIG_FILE`, so
  `~/.aws/config` is never touched. A `flock` guard stops a second copy from starting.
- The launch used (hal has no tmux/screen, so `nohup` + `setsid`):

```bash
cd /data2/home/vcivale/projects/imaging/EAF
export EAF_WSI_ROOT=/data2/home/vcivale/data/WSI
nohup setsid bash scripts/data/download_camelyon.sh \
  > $EAF_WSI_ROOT/logs/downloads/camelyon/launcher.out 2>&1 < /dev/null &
```

- **Resume** after a crash, reboot or `FAILED` marker: run the same command again.
  `aws s3 sync` skips files whose size and mtime already match. Interrupted
  files leave `<name>.<random>` temporaries, which the status script counts as
  "partial/in-flight/extra". Delete them only when no download is running.
- Optional knobs: `CAMELYON_PHASES="2 3"`, `CAMELYON_MAX_CONCURRENCY=4`,
  `CAMELYON_MAX_BANDWIDTH=50MB/s`.
- **Monitor:**

```bash
bash scripts/data/camelyon_download_status.sh            # progress, alive/dead, phase
bash scripts/data/camelyon_download_status.sh --rate 60  # + MB/s and ETA
tail -f $EAF_WSI_ROOT/logs/downloads/camelyon/download.log
```

- **Final integrity check**, after `DONE` exists. It reads 3.7 TB, so expect
  hours:

```bash
bash scripts/data/camelyon_download_status.sh --md5 all --jobs 4
```

- **Stop:** `kill <pid in download.pid>`. The `aws` child is in the same session.
  To kill the whole session, use `pkill -s <pid>`.

## 5. Verification of annotations and labels

`scripts/data/verify_camelyon_labels.py` uses only the stdlib, so it runs with
the system python3 and never with `eaf_env`:

```bash
python3 -I scripts/data/verify_camelyon_labels.py \
  $EAF_WSI_ROOT/datasets/downstream/wsi_level/camelyon16_v1/raw \
  $EAF_WSI_ROOT/datasets/downstream/wsi_level/camelyon17_v1/raw
```

Results (2026-10-20) are below.

**Checksums.** The official `checksums.md5` was checked for every non-image
file: CAMELYON16 had 564/564 OK (160 XML, 399 masks, 3 evaluation files,
README, license) and CAMELYON17 had 105/105 OK (50 XML, 50 masks, 2 evaluation
files, stages.csv, README, license), with 0 FAIL and 0 MISSING. The reports are
`logs/downloads/camelyon/md5_c1{6,7}_20261020T0917*.txt`. `background_tissue/`
is not covered by `checksums.md5`, so its sizes were checked against the bucket
listing instead.

**CAMELYON16.**
- `evaluation/reference.csv` (`image,type,class,center`) has labels for **all
  399 slides**. That covers the training split and the test reference.

| split | type | class | n |
|---|---|---|---:|
| train `normal_*` | normal | negative | 159 |
| train `tumor_*` | tumor | macro | 58 |
| train `tumor_*` | tumor | micro | 53 |
| test `test_*` | normal | negative | 80 |
| test `test_*` | tumor | macro | 22 |
| test `test_*` | tumor | micro | 27 |
| **total** | tumor 160 / normal 239 | | 399 |

- By centre (0/1): normal 150/89, tumor 95/65.
- There are 160 XML files: `tumor_*` 111 and `test_*` 49. Every one of the 160
  tumour slides has an XML file, and no normal slide has one. All 160 parse.
- The XML files hold 4,307 annotations (1.43 M vertices): 3,781 `Tumor` and 525
  `Exclusion`. There is also 1 stray `Dot` annotation with `PartOfGroup="None"`
  (`test_066.xml`, "Annotation 21", a single point). Ignore it when rasterising.
- CAMELYON16 has no ITC class. Lesion size is binary there (macro/micro).

**CAMELYON17.** `stages.csv` has the columns `patient,stage,center` and 601 rows: 100
patient rows (`patient_PPP.zip`) and 500 slide rows. Labels are public **only
for the 100 training patients (000-099)**. The 500 test slides (patients
100-199) are downloaded, but they have no public labels (the challenge
withheld them), so they can be used only for unsupervised or retention
analyses.

| level | label counts (train, 500 slides / 100 patients) |
|---|---|
| slide | negative 318, macro 87, micro 59, itc 36 |
| patient pN | pN0 24, pN0(i+) 11, pN1mi 21, pN1 30, pN2 14 |

- The `center` column (0-4) equals `patient_id // 20` for all 500 slides (0
  mismatches). Use the column, not the derived value.
- There are 50 XML files (10 per centre). All parse. They hold 650
  annotations: 649 `Tumor` and 1 `Exclusion`. By slide label the annotated
  slides are macro 17, micro 17 and itc 16, so they cover ITC lesions too.

Data notes from the official READMEs:
- CAMELYON16 annotations are **not exhaustive** for `tumor_010, 015, 018, 020,
  025, 029, 033, 034, 044, 046, 051, 054, 055, 056, 067, 079, 085, 092, 095,
  110`. Exclude these slides from the tumour-retention analysis, or report
  them separately. `normal_086` was renamed to `tumor_111`, and `test_049` (a
  duplicate) was removed.
- XML groups: `Tumor` polygons, minus `Exclusion` polygons cut out of them
  (`PartOfGroup` attribute). Coordinates are level-0 pixels.
- CAMELYON17: only 50 slides have polygons (10 per centre, all training).
  `patient_103_node_1.tif` was replaced after corruption; it has the same
  category.
- `masks/` normal-tissue regions were detected automatically and may contain
  errors. Tumour regions are rasterised polygons.

## 6. Next preprocessing steps (not run yet)

Follow the dataset enablement checklist in `docs/wsi_dataset_catalog.md`
Section 8. CAMELYON-specific points:

1. **Manifests and identity.** Run `scripts/data/build_raw_slide_manifest.py` on
   `camelyon1{6,7}_v1/raw/images`, using slide_uid `camelyon16:<stem>` /
   `camelyon17:<stem>`. For CAMELYON17 the case is `patient_PPP` and the centre
   is `(PPP mod 100) // 20`. Check the centre against the challenge
   documentation before using it as a site-shift stratum.
2. **Readability and MPP check.** The ASAP-converted generic TIFFs carry
   resolution tags. Spot-check the level-0 MPP (about 0.24-0.25 µm) with
   OpenSlide/tifffile, because TRIDENT and the TITAN geometry depend on it. Some
   CAMELYON17 centres differ.
3. **TRIDENT segmentation and tiling** (CPU segmentation as for CPTAC_EXT,
   `scripts/features/trident_seg_cpu_fp32.py` with grandqc, then patch coords
   at the CONCH v1.5 / TITAN geometry used by the other `_v1` datasets),
   written to `camelyon1{6,7}_v1/artifacts/trident/`. Keep the patch
   coordinates at level 0 so they can be intersected with the XML polygons.
4. **Caches.** Full CONCH v1.5 tiles, then pruned Tile-EAF `src02_keep15`
   (`caches/tile_eaf/camelyon1{6,7}_v1/...`), then Full TITAN
   (`caches/wsi_eaf/camelyon1{6,7}_v1/titan`). WSI-EAF `src01_keep15` is
   computed live, or exported with
   `scripts/features/export_wsi_eaf_embeddings.py --variant eaf_final`.
   Retention analysis also needs the per-tile keep/drop decisions (Tile-EAF
   token-keep masks and WSI-EAF tile-keep indices) saved with the patch coords.
5. **Task definitions** (`configs/registry/tasks.toml`, new `_v2`/extension
   benchmark only, never `_v1`):
   - `camelyon16_metastasis`: binary tumour vs normal, using the official split
     (train = `normal_*`/`tumor_*` 270, test = `test_*` 129). Metric AUROC,
     with balanced accuracy as secondary.
   - `camelyon17_pn_slide`: 4-class slide label negative/itc/micro/macro on
     the 500 labelled training slides (the test-split labels are not public), with **patient-grouped** CV
     (leave-one-centre-out as the site-shift variant). Patient pN-stage
     (pN0, pN0(i+), pN1mi, pN1, pN2) is an optional patient-level task.
   - Cross-dataset detection: train on CAMELYON16, test on CAMELYON17 binary
     (any metastasis vs negative).
   - **Tumour-region retention**: for every annotated tumour slide (excluding
     the non-exhaustive list), compute the fraction of tumour-overlapping
     tiles (or tumour area) kept vs keep ratio, against the tumour fraction
     expected under random selection. Report it for Tile-EAF and WSI-EAF.
   - **Lesion-size stratification**: report detection sensitivity and
     retention by CAMELYON16 `class` (macro/micro) and CAMELYON17 slide label
     (macro/micro/itc). Optionally derive the largest lesion diameter from the
     XML polygons using the TNM cut-offs: ITC ≤ 0.2 mm, micro 0.2-2 mm,
     macro > 2 mm.

## 7. Registry entries (written to `configs/registry/datasets.toml` on 2026-10-20)

```toml
[datasets.camelyon16]
source_family = "camelyon"
role = "downstream"
raw_path = "datasets/downstream/wsi_level/camelyon16_v1/raw/images"
raw_format = "tif"
cancer_type = "breast_lymph_node"
availability = "partial"
cache_key = "camelyon16_v1"
labels_path = "datasets/downstream/wsi_level/camelyon16_v1/raw/evaluation/reference.csv"
notes = "Downloading from s3://camelyon-dataset (CC0), started 2026-10-20; NOT READY. 399 WSIs + 160 XML annotations. See docs/datasets/camelyon.md."

[datasets.camelyon17]
source_family = "camelyon"
role = "downstream"
raw_path = "datasets/downstream/wsi_level/camelyon17_v1/raw/images"
raw_format = "tif"
cancer_type = "breast_lymph_node"
availability = "partial"
cache_key = "camelyon17_v1"
labels_path = "datasets/downstream/wsi_level/camelyon17_v1/raw/stages.csv"
notes = "Downloading from s3://camelyon-dataset (CC0), started 2026-10-20; NOT READY. 1000 WSIs (500 labelled train), 50 XML annotations. See docs/datasets/camelyon.md."
```
