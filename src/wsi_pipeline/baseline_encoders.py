"""Low-resolution selector pre-passes for the wsi_baselines_v1 comparison (owner: subagent B).

The scorer produces one score per LOW-resolution tile; the top-k tiles are then zoomed in to the 20x/512-px
TRIDENT tiles that overlap them (``tile_selection.map_lowres_to_highres``) and re-encoded downstream.

``eagle``       Faithful EAGLE selector (Neidlinger et al., Nat Commun 17:5740, 2026; github.com/KatherLab/EAGLE).
                STAMP-Benchmark tiling at 2 MPP / 224 px (448 um) over the WHOLE slide, Canny background rejection
                (thresholds 40/100, reject < 2 % edge pixels), CTransPath features (ImageNet mean/std), frozen CHIEF
                ABMIL attention (pre-softmax ``attention_raw``), ``torch.topk`` k=25. Needs gated weights.

The official model code is vendored verbatim under ``third_party/`` (see the SOURCE.txt files there):
CHIEF (GPL-3.0 / AGPL-3.0, non-commercial) and the STAMP-Benchmark CTransPath Swin-T (MIT + TransPath GPL-3.0).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import hashlib
import os
from pathlib import Path
import time
from typing import Any

import numpy as np

# ---- reference / provenance --------------------------------------------------------------------------------------
REFERENCE_REPOS = {
    "eagle": {"url": "https://github.com/KatherLab/EAGLE", "commit": "8d6af5aa6dafa4f643fdd24f2be4c2033d10d310",
              "license": "GPL-3.0"},
    "stamp_benchmark": {"url": "https://github.com/KatherLab/STAMP-Benchmark",
                        "commit": "4fb4a31688e1196e0f866923c150fd4c34897326", "license": "MIT"},
    "chief": {"url": "https://github.com/hms-dbmi/CHIEF", "commit": "1abed334e674ad2b6ee0430d1ce7d0b566420bb4",
              "license": "AGPL-3.0 (LICENSE file) / GPLv3 non-commercial academic (README)"},
    "ctranspath": {"url": "https://github.com/Xiyue-Wang/TransPath", "commit": "26c61940312dbb239351eff46fe08c884e9e5c3e",
                   "license": "GPL-3.0"},
}

# EAGLE constants (README "Microns: 448, pixel size 224"; STAMP concurrent_canny_rejection.py L23/L31; EAGLE k=25).
EAGLE_TILE_UM = 448.0
EAGLE_TILE_PX = 224
EAGLE_MPP = EAGLE_TILE_UM / EAGLE_TILE_PX  # 2.0
CANNY_LOW, CANNY_HIGH = 40, 100
CANNY_MIN_EDGE_PERCENT = 2.0
EAGLE_K = 25
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
CTRANSPATH_SHA256 = "7c998680060c8743551a412583fac689db43cec07053b72dfec6dcd810113539"  # STAMP feature_extractors.py L45

WEIGHT_FILES = {"ctranspath": ("EAF_CTRANSPATH_CKPT", "ctranspath/ctranspath.pth"),
                "chief": ("EAF_CHIEF_CKPT", "chief/CHIEF_pretraining.pth")}
WEIGHT_HELP = {
    "ctranspath": "CTransPath weights (sha256 7c998680...) from the public Google-Drive link in "
                  "https://github.com/Xiyue-Wang/TransPath#readme",
    "chief": "CHIEF_pretraining.pth is gated: request access via the form linked in https://github.com/hms-dbmi/CHIEF "
             "(Google Drive folder 1uRv9A1HuTW5m_pJoyMzdN31bE1i-tDaV) or copy it out of docker image chiefcontainer/chief",
}


def weights_path(name: str) -> Path:
    """Resolve a baseline weight file; fail with an actionable message when it is absent."""
    env, filename = WEIGHT_FILES[name]
    root = Path(os.environ.get("EAF_WSI_ROOT", "/data2/home/vcivale/projects/imaging/data/WSI"))
    path = Path(os.environ[env]) if os.environ.get(env) else root / "checkpoints/frozen/baselines" / filename
    if not path.is_file():
        raise FileNotFoundError(f"{name} weights not found at {path}. {WEIGHT_HELP[name]}; place the file there "
                                f"or set {env}=/path/to/{filename}.")
    return path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


# ---- tiling --------------------------------------------------------------------------------------------------------
def canny_rejected(tile: np.ndarray) -> bool:
    """STAMP-Benchmark ``canny_fcn`` (concurrent_canny_rejection.py L11-36): True = background, drop the tile."""
    import cv2
    from PIL import Image

    grey = np.array(Image.fromarray(tile).convert("L"))
    edge = cv2.Canny(grey, CANNY_LOW, CANNY_HIGH)
    edge = edge / np.max(edge) if np.max(edge) != 0 else 0
    pct = (np.sum(np.sum(edge)) / (grey.shape[0] * grey.shape[1])) * 100 if grey.size else 0
    return bool(pct < CANNY_MIN_EDGE_PERCENT)


def stamp_grid(width0: int, height0: int, mpp0: float, *, tile_um: float = EAGLE_TILE_UM,
               tile_px: int = EAGLE_TILE_PX) -> tuple[np.ndarray, int]:
    """Level-0 coords of STAMP-Benchmark's non-overlapping grid (loading_slides.load_slide + reject_background).

    STAMP resizes the slide in 8x8 chunks (stride = ceil(dim/8), chunk -> round(stride*mpp0/target_mpp) px), then cuts
    ``tile_px`` tiles from the origin of the resized image; the per-axis level-0 scale is stride/chunk_px. Tiles that
    fall into the ceil() padding are black there and always Canny-rejected.
    """
    target_mpp = tile_um / tile_px
    axes = []
    for dim in (width0, height0):
        stride = int(np.ceil(dim / 8))
        chunk = int(np.round(stride * mpp0 / target_mpp))
        axes.append((chunk * 8 // tile_px, stride / chunk))
    (n_cols, sx), (n_rows, sy) = axes
    cols, rows = np.meshgrid(np.arange(n_cols), np.arange(n_rows))
    coords = np.stack([np.round(cols.ravel() * tile_px * sx), np.round(rows.ravel() * tile_px * sy)], 1)
    return coords.astype(np.int64), int(round(tile_px * sx))


#: Yottixel (KimiaLabMayo/yottixel@7ef1239, yottixel_kimianet/helper_functions.py L137-145): each patch is read at
#: 5x (level 1 + resize to 250 px for a 1000 px@20x patch) and its feature is (rgb / 255).mean over pixels (3-d).
#: A TRIDENT 512 px@20x tile is 128 px at 5x.
YOTTIXEL_5X_PX = 128


def yottixel_rgb_features(slide: Any, coords: np.ndarray, size_l0: int, *, threads: int = 8) -> np.ndarray:
    """Yottixel's k-means feature for each TRIDENT tile: mean RGB / 255 of its footprint read at 5x.

    The footprint ``[x, x + size_l0)^2`` is read from the coarsest pyramid level not coarser than 5x and resized
    (bicubic, PIL's default as in L141-142) to 128 px, i.e. the official level-1 read + resize to 5x.
    """
    tiles = read_tiles(slide, coords, size_l0, YOTTIXEL_5X_PX, threads=threads)
    return np.stack([(np.asarray(t) / 255.).reshape(-1, 3).mean(axis=0) for t in tiles]) if tiles else np.empty((0, 3))


def open_wsi(path: str | Path) -> Any:
    """OpenSlide handle, or a ``czi_reader.CziDocument`` for Zeiss ``.czi`` (SURGEN: OpenSlide cannot decode JPEG XR).
    Coordinates are level-0 px relative to the CZI bounding rectangle, as in TRIDENT and ``OpenSlideCoordinateDataset``."""
    if Path(path).suffix.lower() == ".czi":
        from . import czi_reader

        return czi_reader.open_czi(path)
    import openslide

    from .dicom_sm import install_openslide_ybr_fix  # DICOM J2K "YBR_ICT" frames come back as raw YCbCr (CPTAC_EXT)

    install_openslide_ybr_fix()
    return openslide.OpenSlide(str(path))


def _is_czi(slide: Any) -> bool:
    from .czi_reader import CziDocument

    return isinstance(slide, CziDocument)


def wsi_dimensions(slide: Any) -> tuple[int, int]:
    """Level-0 (width, height): openslide ``dimensions``; CZI total bounding rectangle."""
    if _is_czi(slide):
        rect = slide.doc.total_bounding_rectangle
        return int(rect.w), int(rect.h)
    return tuple(slide.dimensions)


def _read_tiles_czi(slide: Any, coords: np.ndarray, size_l0: int, out_px: int, *, threads: int = 8,
                    info: dict | None = None) -> list:
    """``czi_reader.read_window`` per tile (deepest stored level with >= out_px, then bicubic): the exact read of the
    CZI tile-cache path. pylibCZIrw handles are not shared across threads: each worker opens its own."""
    import threading

    from PIL import Image

    from . import czi_reader

    local, handles, lock = threading.local(), [], threading.Lock()

    def one(xy):
        if not hasattr(local, "handle"):
            local.handle = czi_reader.open_czi(slide.path, slide._backend)
            with lock:
                handles.append(local.handle)
        return Image.fromarray(czi_reader.read_window(local.handle, (int(xy[0]), int(xy[1])), size_l0, out_px))

    try:
        with ThreadPoolExecutor(threads) as pool:
            tiles = list(pool.map(one, coords))
    finally:
        for h in handles:
            h.close()
    if info is not None:
        info["level0_fallback"] = False
    return tiles


def read_tiles(slide: Any, coords: np.ndarray, size_l0: int, out_px: int, *, threads: int = 8,
               info: dict | None = None) -> list:
    """Pyramid-level reads of square tiles (same helper the cached path uses via read_from_pyramid).

    A corrupt pyramid level (e.g. BRACS_1791.svs level 1: "Not a JPEG file") makes OpenSlide errors sticky on the
    handle, so the whole slide is re-read at level 0 from a fresh handle; ``info["level0_fallback"]`` records it.
    """
    if _is_czi(slide):  # Zeiss CZI (SURGEN): pylibCZIrw, one handle per thread (the same window read as the tile cache)
        return _read_tiles_czi(slide, coords, size_l0, out_px, threads=threads, info=info)
    import openslide

    from .patch_dataset import read_openslide_tile

    def run(handle, pyramid):
        with ThreadPoolExecutor(threads) as pool:
            return list(pool.map(lambda xy: read_openslide_tile(handle, int(xy[0]), int(xy[1]), size_l0, out_px,
                                                                pyramid=pyramid), coords))

    try:
        tiles = run(slide, True)
        fallback = False
    except openslide.OpenSlideError:
        fresh = openslide.OpenSlide(slide._filename)
        try:
            tiles = run(fresh, False)
        finally:
            fresh.close()
        fallback = True
    if info is not None:
        info["level0_fallback"] = fallback
    return tiles


def slide_mpp(slide: Any, fallback: float | None = None) -> float:
    """openslide mpp-x (CZI: the Scaling/Distance pixel size); ``fallback`` when it is missing or implausible (HISTAI
    TIFFs report mpp-x = 1000)."""
    if _is_czi(slide):
        from . import czi_reader

        value = czi_reader.parse_scaling_mpp(slide.doc.metadata)["mpp"]
    else:
        import openslide

        value = slide.properties.get(openslide.PROPERTY_NAME_MPP_X)
    if value is not None and 0 < float(value) < 4:
        return float(value)
    if fallback:
        return float(fallback)
    raise ValueError(f"slide openslide.mpp-x={value!r} missing or implausible; pass mpp0 explicitly")


# ---- models --------------------------------------------------------------------------------------------------------
class CTransPathAdapter:
    """CTransPath (STAMP-Benchmark ``FeatureExtractorCTP``) behind the TileTeacherAdapter cache interface.

    ``final_attention`` is a uniform placeholder (Swin has no CLS attention); only ``tile_embeddings`` is meaningful.
    """

    name = "ctranspath"
    revision = "xiyuewang-ctranspath-7c998680"
    input_size = EAGLE_TILE_PX

    def __init__(self, checkpoint: Path | None = None, *, device: Any = None, verify_sha: bool = True) -> None:
        import torch
        from torch import nn
        from torchvision import transforms

        from third_party.ctranspath.swin_transformer import ConvStem, swin_tiny_patch4_window7_224

        self.model = swin_tiny_patch4_window7_224(embed_layer=ConvStem, pretrained=False)
        self.model.head = nn.Identity()
        if checkpoint is not None:
            if verify_sha and sha256_file(checkpoint) != CTRANSPATH_SHA256:
                raise ValueError(f"{checkpoint}: sha256 != {CTRANSPATH_SHA256} (STAMP/EAGLE CTransPath)")
            self.model.load_state_dict(torch.load(checkpoint, map_location="cpu")["model"], strict=True)
        self.model.eval()
        if device is not None:
            self.model.to(device)
        self.transform = transforms.Compose([transforms.Resize(224), transforms.CenterCrop(224), transforms.ToTensor(),
                                             transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])

    @classmethod
    def from_default_weights(cls, *, device: Any = None) -> "CTransPathAdapter":
        return cls(weights_path("ctranspath"), device=device)

    def to(self, device: Any) -> "CTransPathAdapter":
        self.model.to(device)
        return self

    def extract_final(self, images: Any):
        import torch

        from .model_adapters import TileTeacherFinalOutput

        with torch.inference_mode():
            emb = self.model(images.to(next(self.model.parameters()).device))
        return TileTeacherFinalOutput(final_attention=torch.ones(images.shape[0], 1, dtype=torch.float16),
                                      tile_embeddings=emb.detach().to("cpu", torch.float16))


def load_chief(checkpoint: Path | None = None, *, device: Any = None):
    """EAGLE ``load_chief_model`` (main_feature_extraction.py L40-51): small, dropout, 2 classes, drop organ_embedding."""
    import torch

    from third_party.eagle.CHIEF import CHIEF

    model = CHIEF(size_arg="small", dropout=True, n_classes=2)
    state = torch.load(checkpoint or weights_path("chief"), map_location="cpu")
    state.pop("organ_embedding", None)
    model.load_state_dict(state, strict=True)
    return model.eval().to(device or "cpu")


def chief_scores(chief: Any, features: Any) -> Any:
    """CHIEF ``attention_raw`` (pre-softmax, shape [N]); EAGLE ranks on it directly (eagle_features.py L213-214)."""
    import torch

    with torch.no_grad():
        return chief(features.float())["attention_raw"].squeeze(0)


def eagle_topk(scores: Any, k: int) -> np.ndarray:
    """EAGLE selection: ``torch.topk(attention_raw, min(k, N))`` (main_feature_extraction.py L337-338); sorted indices."""
    import torch

    scores = torch.as_tensor(scores).flatten().float().cpu()
    return np.sort(torch.topk(scores, min(int(k), scores.numel())).indices.numpy()).astype(np.int64)


# ---- score sidecars ------------------------------------------------------------------------------------------------
def write_selection_scores(path: Path, *, slide_id: str, coords: np.ndarray, scores: np.ndarray,
                           patch_size_level0: int, scorer: str, metadata: dict | None = None) -> Path:
    """``<cache_key>/<method>_scores@<mpp>mpp/<slide>.npyd`` = coords.npy + selection_scores.npy + metadata.json."""
    from .numpy_store import NumpyStoreWriter

    with NumpyStoreWriter(path, {"kind": "selection_scores", "slide_id": slide_id, "scorer": scorer,
                                 "patch_size_level0": int(patch_size_level0), **(metadata or {})},
                          replace=True) as store:
        store.write("coords", np.asarray(coords, dtype=np.int64))
        store.write("selection_scores", np.asarray(scores, dtype=np.float32))
    return Path(path)


# ---- end-to-end in-memory pre-pass (for timing, subagent C) -----------------------------------------------------
@dataclass
class PrepassModels:
    method: str
    encoder: Any  # CTransPathAdapter
    scorer: Any   # CHIEF module
    device: Any


def load_prepass_models(method: str, *, device: Any = "cuda", hf_token: str | None = None) -> PrepassModels:
    import torch

    device = torch.device(device)
    if method == "eagle":
        return PrepassModels(method, CTransPathAdapter.from_default_weights(device=device),
                             load_chief(device=device), device)
    raise ValueError(f"unknown pre-pass method {method!r} (eagle)")


@dataclass
class PrepassResult:
    lowres_coords: np.ndarray      # [M,2] level-0 coords of low-res tiles that were scored
    lowres_size_l0: int
    scores: np.ndarray             # [M]
    selected_lowres: np.ndarray    # sorted indices into lowres_coords (top-k)
    selected_highres: np.ndarray | None  # sorted indices into high_coords (zoom-in), None if high_coords not given
    n_grid: int                    # tiles read before background rejection
    timings: dict = field(default_factory=dict)
    selected_images: list | None = None  # PIL 224-px tiles of selected_lowres (EAGLE's Virchow2 re-encoding input)


def run_prepass(method: str, wsi_path: str | Path, *, k: int = EAGLE_K, models: PrepassModels,
                high_coords: np.ndarray | None = None, high_size_l0: int | None = None, mpp0: float | None = None,
                batch_size: int = 128, read_threads: int = 8) -> PrepassResult:
    """Raw WSI -> low-res tiles -> encoder -> scorer -> top-k -> zoom-in to 20x tiles, all in memory.

    eagle:      STAMP 2 MPP/224 px grid over the whole slide + Canny filter (mpp0, else a plausible openslide mpp-x,
                else 256 / high_size_l0 from the TRIDENT 20x/512-px footprint).
    ``high_coords``/``high_size_l0`` (TRIDENT 20x tiles), when given, are used for the zoom-in mapping.
    Timings (s, CUDA-synchronised): read, filter, encode, score, select. Model loading is excluded.
    """
    import openslide
    import torch

    dev = torch.device(models.device)
    sync = (lambda: torch.cuda.synchronize(dev)) if dev.type == "cuda" else (lambda: None)
    t: dict[str, float] = {}
    now = time.perf_counter
    start = now()
    slide = openslide.OpenSlide(str(wsi_path))
    try:
        if method == "eagle":
            # fallback: TRIDENT's 20x (0.5 MPP) 512-px footprint ``high_size_l0`` implies mpp0 = 256 / high_size_l0
            grid, size_l0 = stamp_grid(*slide.dimensions,
                                       mpp0 or slide_mpp(slide, high_size_l0 and 256.0 / high_size_l0))
            images = read_tiles(slide, grid, size_l0, EAGLE_TILE_PX, threads=read_threads)
            t["read"] = now() - start
            mark = now()
            keep = np.array([not canny_rejected(np.asarray(im)) for im in images], dtype=bool)
            coords, images = grid[keep], [im for im, kept in zip(images, keep) if kept]
            t["filter"] = now() - mark
        else:
            raise ValueError(f"unknown pre-pass method {method!r}")
    finally:
        slide.close()
    if len(coords) == 0:
        raise RuntimeError(f"{wsi_path}: no low-res tissue tiles")

    mark = now()
    feats = []
    for i in range(0, len(images), batch_size):
        batch = torch.stack([models.encoder.transform(im) for im in images[i:i + batch_size]]).to(dev)
        with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            feats.append(models.encoder.extract_final(batch).tile_embeddings.to(dev))
    feats = torch.cat(feats).float()
    sync()
    t["encode"] = now() - mark

    mark = now()
    scores = chief_scores(models.scorer, feats)
    sync()
    t["score"] = now() - mark

    mark = now()
    selected = eagle_topk(scores, k)
    selected_high = None
    if high_coords is not None and high_size_l0 is not None:
        from .tile_selection import map_lowres_to_highres

        selected_high = np.asarray(map_lowres_to_highres(coords[selected], size_l0, high_coords, high_size_l0))
    t["select"] = now() - mark
    t["total"] = now() - start
    return PrepassResult(coords, size_l0, scores.detach().float().cpu().numpy(), selected, selected_high,
                         len(grid), t, [images[i] for i in selected])
