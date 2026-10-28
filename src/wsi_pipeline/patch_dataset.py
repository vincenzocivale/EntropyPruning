from __future__ import annotations

import bisect
import math
from pathlib import Path
from typing import Callable, Iterator, Sequence

import h5py
import numpy as np
import torch
from .numpy_store import preferred_path, read_array, read_metadata
from PIL import Image
from torch.utils.data import Dataset, Sampler


def read_openslide_tile(slide, x: int, y: int, size_level0: int, output_size: int, *, pyramid: bool = False) -> Image.Image:
    """Read one square level-0 window and resize it to ``output_size`` (bicubic).

    ``pyramid=False`` (default, every existing 20x cache) always reads level 0. ``pyramid=True`` reads the
    coarsest pyramid level whose downsample does not exceed ``size_level0 / output_size``; used for
    low-magnification tiles (1/2 MPP baselines) whose level-0 footprint would otherwise be 4-16x oversampled.
    """
    level, size = 0, int(size_level0)
    if pyramid:
        target = size_level0 / output_size
        level = max(i for i, d in enumerate(slide.level_downsamples) if d <= target + 1e-6)
        size = int(round(size_level0 / slide.level_downsamples[level]))
    image = slide.read_region((x, y), level, (size, size)).convert("RGB")
    if image.size != (output_size, output_size):
        image = image.resize((output_size, output_size), Image.Resampling.BICUBIC)
    return image


class OpenSlideCoordinateDataset(Dataset):
    """Read level-0 patches lazily from an OpenSlide-compatible WSI."""

    def __init__(
        self,
        wsi_path: Path,
        coords_path: Path,
        transform: Callable[[Image.Image], torch.Tensor],
        *,
        output_size: int,
        patch_size_level0: int | None = None,
        openslide_cache_bytes: int = 0,
    ) -> None:
        self.wsi_path = Path(wsi_path)
        self.coords_path = Path(coords_path)
        self.transform = transform
        self.output_size = int(output_size)
        if self.output_size <= 0:
            raise ValueError("output_size must be positive")
        resolved_coords = preferred_path(self.coords_path)
        if resolved_coords.suffix == ".npyd":
            self.coords = np.asarray(read_array(resolved_coords, "coords"), dtype=np.int64)
            attrs = read_metadata(resolved_coords)
            attr_value = attrs.get("_hdf5_object_attrs", {}).get("coords", {}).get("patch_size_level0")
            if attr_value is None:
                attr_value = attrs.get("patch_size_level0")
            # Opt-in, written only by scripts/features/cache_lowres_tiles.py coords files.
            self.read_from_pyramid = bool(attrs.get("read_from_pyramid", False))
        else:
            self.read_from_pyramid = False
            with h5py.File(resolved_coords, "r") as handle:
                self.coords = np.asarray(handle["coords"][:], dtype=np.int64)
                attr_value = handle["coords"].attrs.get("patch_size_level0")
                if attr_value is None:
                    attr_value = handle.attrs.get("patch_size_level0")
        self.patch_size_level0 = int(patch_size_level0 or attr_value or output_size)
        self.openslide_cache_bytes = int(openslide_cache_bytes)
        if self.openslide_cache_bytes < 0:
            raise ValueError("openslide_cache_bytes must be non-negative")
        self._slide = None

    def __len__(self) -> int:
        return int(self.coords.shape[0])

    def _is_czi(self) -> bool:
        return self.wsi_path.suffix.lower() == ".czi"

    def _get_slide(self):
        if self._slide is None and self._is_czi():
            # Zeiss CZI (SURGEN): OpenSlide cannot decode JPEG XR; use the repo's pylibCZIrw reader. Coordinates
            # are TRIDENT level-0 coords (relative to the CZI bounding rectangle) -- the origin is added there.
            from . import czi_reader

            self._slide = czi_reader.open_czi(self.wsi_path)
        elif self._slide is None:
            import openslide

            from .dicom_sm import install_openslide_ybr_fix  # DICOM J2K "YBR_ICT" frames come back as raw YCbCr (CPTAC_EXT)

            install_openslide_ybr_fix()
            self._slide = openslide.OpenSlide(str(self.wsi_path))
            if self.openslide_cache_bytes:
                self._slide.set_cache(openslide.OpenSlideCache(self.openslide_cache_bytes))
        return self._slide

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        x, y = (int(v) for v in self.coords[index, :2])
        slide = self._get_slide()
        if self._is_czi():
            from . import czi_reader

            arr = czi_reader.read_window(slide, (x, y), self.patch_size_level0, self.output_size)
            return self.transform(Image.fromarray(arr)), torch.tensor([x, y], dtype=torch.int64)
        image = read_openslide_tile(slide, x, y, self.patch_size_level0, self.output_size,
                                    pyramid=self.read_from_pyramid)
        return self.transform(image), torch.tensor([x, y], dtype=torch.int64)

    def __del__(self) -> None:
        slide = getattr(self, "_slide", None)
        if slide is not None:
            try:
                slide.close()  # openslide handle or czi_reader.CziDocument
            except Exception:
                pass


class MultiSlideCoordinateDataset(Dataset):
    """Concatenate WSI coordinate datasets while retaining slide/local indexes.

    Each DataLoader worker receives one copy of this object. Every child dataset opens
    its OpenSlide handle lazily, so workers can prefetch the next WSI without creating
    a fresh worker pool at every slide boundary.
    """

    def __init__(
        self,
        wsi_paths: Sequence[Path],
        coords_paths: Sequence[Path],
        transform: Callable[[Image.Image], torch.Tensor],
        *,
        output_size: int,
        openslide_cache_bytes: int = 0,
    ) -> None:
        if len(wsi_paths) != len(coords_paths):
            raise ValueError("wsi_paths and coords_paths must have equal length")
        if not wsi_paths:
            raise ValueError("At least one slide is required")
        self.datasets = [
            OpenSlideCoordinateDataset(
                Path(wsi_path), Path(coords_path), transform, output_size=output_size,
                openslide_cache_bytes=openslide_cache_bytes,
            )
            for wsi_path, coords_path in zip(wsi_paths, coords_paths)
        ]
        self.lengths = tuple(len(dataset) for dataset in self.datasets)
        cumulative = 0
        self.offsets = []
        for length in self.lengths:
            self.offsets.append(cumulative)
            cumulative += length
        self.total = cumulative
        self.ends = tuple(
            offset + length for offset, length in zip(self.offsets, self.lengths)
        )

    def __len__(self) -> int:
        return self.total

    def __getitem__(
        self, index: int
    ) -> tuple[torch.Tensor, torch.Tensor, int, int]:
        if index < 0:
            index += self.total
        if not 0 <= index < self.total:
            raise IndexError(index)
        slide_index = bisect.bisect_right(self.ends, index)
        local_index = index - self.offsets[slide_index]
        image, coords = self.datasets[slide_index][local_index]
        return image, coords, slide_index, local_index


class SlideSequentialBatchSampler(Sampler[list[int]]):
    """Yield full batches in slide order without crossing WSI boundaries."""

    def __init__(self, lengths: Sequence[int], batch_size: int) -> None:
        self.lengths = tuple(int(length) for length in lengths)
        self.batch_size = int(batch_size)
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if any(length <= 0 for length in self.lengths):
            raise ValueError("Every slide must contain at least one tile")

    def __iter__(self) -> Iterator[list[int]]:
        offset = 0
        for length in self.lengths:
            stop = offset + length
            for start in range(offset, stop, self.batch_size):
                yield list(range(start, min(start + self.batch_size, stop)))
            offset = stop

    def __len__(self) -> int:
        return sum(math.ceil(length / self.batch_size) for length in self.lengths)
