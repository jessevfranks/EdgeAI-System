"""Compute and store per-instance VARI maps from processed RGB frames."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw

from .acquisition import FrameMetadata
from .inference import Detection, InferenceResult, Segment


@dataclass(frozen=True, slots=True)
class InstanceVari:
    """An instance's VARI pixels and counts; maximum bounds are exclusive."""

    instance_index: int
    instance: Detection
    bounds: tuple[int, int, int, int]
    pixels: NDArray[np.float32]
    total_pixels: int
    valid_pixels: int


@dataclass(frozen=True, slots=True)
class VariResult:
    """Computed instances and stored outputs for one frame."""

    metadata: FrameMetadata
    processed_path: Path
    json_path: Path
    npz_path: Path
    instances: tuple[InstanceVari, ...]


class VariCalculator:
    """Reuse a storage directory while computing VARI for inference results."""

    def __init__(self, storage_root: str | Path = "data/onboard") -> None:
        self.vari_dir = Path(storage_root).expanduser().resolve() / "vari"
        self.vari_dir.mkdir(parents=True, exist_ok=True)

    def compute(self, result: InferenceResult) -> VariResult:
        """Compute VARI over boxes or polygons and replace this frame's outputs."""
        if not isinstance(result, InferenceResult):
            raise TypeError("VariCalculator expects an InferenceResult")
        if not result.processed_path.is_file():
            raise FileNotFoundError(
                f"Processed image does not exist: {result.processed_path}"
            )
        with Image.open(result.processed_path) as image:
            rgb = np.asarray(image.convert("RGB"), dtype=np.float32)

        instances = tuple(
            self._compute_instance(index, instance, rgb)
            for index, instance in enumerate(result.instances)
        )
        stem = Path(result.metadata.filename).stem
        output = VariResult(
            metadata=result.metadata,
            processed_path=result.processed_path,
            json_path=self.vari_dir / f"{stem}.json",
            npz_path=self.vari_dir / f"{stem}.npz",
            instances=instances,
        )
        self._save(output, result.json_path)
        return output

    @staticmethod
    def _compute_instance(
        index: int, instance: Detection, rgb: NDArray[np.float32]
    ) -> InstanceVari:
        coordinates = (
            instance.x_min, instance.y_min, instance.x_max, instance.y_max
        )
        if not all(math.isfinite(value) for value in coordinates):
            raise ValueError(f"Instance {index} has nonfinite box coordinates")
        if instance.x_min > instance.x_max or instance.y_min > instance.y_max:
            raise ValueError(f"Instance {index} has reversed box coordinates")

        height, width = rgb.shape[:2]
        x_min = min(width, max(0, math.floor(instance.x_min)))
        y_min = min(height, max(0, math.floor(instance.y_min)))
        x_max = min(width, max(0, math.ceil(instance.x_max)))
        y_max = min(height, max(0, math.ceil(instance.y_max)))
        crop = rgb[y_min:y_max, x_min:x_max]
        red, green, blue = crop[..., 0], crop[..., 1], crop[..., 2]
        denominator = green + red - blue
        pixels = np.full(denominator.shape, np.nan, dtype=np.float32)
        valid = denominator != 0
        total_pixels = pixels.size
        if isinstance(instance, Segment):
            mask = Image.new("1", (x_max - x_min, y_max - y_min))
            if pixels.size and len(instance.polygon) >= 3:
                points = [
                    (math.floor(x) - x_min, math.floor(y) - y_min)
                    for x, y in instance.polygon
                ]
                ImageDraw.Draw(mask).polygon(points, fill=1)
            covered = np.asarray(mask, dtype=bool)
            valid &= covered
            total_pixels = np.count_nonzero(covered)
        np.divide(green - red, denominator, out=pixels, where=valid)
        return InstanceVari(
            instance_index=index,
            instance=instance,
            bounds=(x_min, y_min, x_max, y_max),
            pixels=pixels,
            total_pixels=int(total_pixels),
            valid_pixels=int(np.count_nonzero(np.isfinite(pixels))),
        )

    @staticmethod
    def _save(result: VariResult, inference_json_path: Path) -> None:
        arrays = {}
        records = []
        for instance in result.instances:
            key = f"instance_{instance.instance_index}"
            arrays[key] = instance.pixels
            records.append({
                "instance_index": instance.instance_index,
                "instance": asdict(instance.instance),
                "bounds": instance.bounds,
                "array_key": key,
                "total_pixels": instance.total_pixels,
                "valid_pixels": instance.valid_pixels,
            })
        record = {
            "frame_id": result.metadata.frame_id,
            "captured_at": result.metadata.captured_at.isoformat(),
            "processed_path": str(result.processed_path),
            "inference_json_path": str(inference_json_path),
            "npz_path": str(result.npz_path),
            "instances": records,
        }
        # Validate JSON before writing either output (NaN is only valid in NPZ).
        serialized = json.dumps(record, indent=2, allow_nan=False) + "\n"
        np.savez_compressed(result.npz_path, **arrays)
        result.json_path.write_text(serialized, encoding="utf-8")
