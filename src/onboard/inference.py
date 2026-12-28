"""Run YOLO detection or instance segmentation on processed onboard frames."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from PIL import Image
from ultralytics import YOLO

from .acquisition import FrameMetadata
from .config import InferenceTask, validate_task
from .processing import ProcessedFrame

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class Detection:
    """One detected object in processed-image pixel coordinates."""

    x_min: float
    y_min: float
    x_max: float
    y_max: float
    class_id: int
    class_name: str
    confidence: float


@dataclass(frozen=True, slots=True)
class Segment(Detection):
    """A detected instance with a polygon in processed-image pixel coordinates."""

    polygon: tuple[tuple[float, float], ...]


@dataclass(frozen=True, slots=True)
class InferenceResult:
    """Stored outputs and instances for one processed frame."""

    metadata: FrameMetadata
    model_path: Path
    processed_path: Path
    annotated_path: Path
    json_path: Path
    task: InferenceTask
    instances: tuple[Detection, ...]


def yolo_class():
    """Return the model class so inference tests can substitute a fake."""
    return YOLO


class _DetectionStrategy:
    collection = "detections"

    def instances(self, result: Any) -> tuple[Detection, ...]:
        if result.masks is not None and len(result.masks):
            raise ValueError("Task 'detect' received instance masks from the model")
        return self._boxes(result)

    @staticmethod
    def _boxes(result: Any) -> tuple[Detection, ...]:
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return ()

        return tuple(
            Detection(
                x_min=float(row[0]),
                y_min=float(row[1]),
                x_max=float(row[2]),
                y_max=float(row[3]),
                class_id=int(class_id),
                class_name=str(result.names[int(class_id)]),
                confidence=float(confidence),
            )
            for row, confidence, class_id in zip(
                boxes.xyxy.cpu().tolist(),
                boxes.conf.cpu().tolist(),
                boxes.cls.cpu().tolist(),
                strict=True,
            )
        )


class _SegmentationStrategy(_DetectionStrategy):
    collection = "segments"

    def instances(self, result: Any) -> tuple[Segment, ...]:
        boxes = self._boxes(result)
        polygons = () if result.masks is None else result.masks.xy
        if len(boxes) != len(polygons):
            raise ValueError("Expected one mask per box for task 'segment'")
        return tuple(
            Segment(**asdict(box), polygon=tuple((float(x), float(y)) for x, y in xy))
            for box, xy in zip(boxes, polygons, strict=True)
        )


class InferencePipeline:
    """Load one CPU checkpoint or CUDA engine for processed-frame inference."""

    def __init__(
        self,
        model_path: str | Path,
        device: str = "0",
        imgsz: int = 640,
        confidence: float = 0.25,
        iou: float = 0.7,
        storage_root: str | Path = "data/onboard",
        *,
        task: InferenceTask,
    ) -> None:
        validate_task(task)
        self.task = task
        self._strategy = _DetectionStrategy() if task == "detect" else _SegmentationStrategy()
        self.model_path = Path(model_path).expanduser().resolve()
        self.device = device.strip().lower()
        if self.device == "cpu":
            required_suffix = ".pt"
        elif self.device.isdecimal():
            required_suffix = ".engine"
        else:
            raise ValueError("Device must be 'cpu' or a CUDA index such as '0'")
        if self.model_path.suffix.lower() != required_suffix:
            raise ValueError(
                f"Device '{self.device}' requires a {required_suffix} inference model"
            )
        if not self.model_path.is_file():
            raise FileNotFoundError(f"Inference model does not exist: {self.model_path}")

        self.imgsz = imgsz
        self.confidence = confidence
        self.iou = iou

        self.model = yolo_class()(str(self.model_path), task=task)
        self._check_model_task(getattr(self.model, "task", None))

        storage_root = Path(storage_root).expanduser().resolve()
        self.annotated_dir = storage_root / "annotated"
        self.results_dir = storage_root / self._strategy.collection
        self.annotated_dir.mkdir(parents=True, exist_ok=True)
        self.results_dir.mkdir(parents=True, exist_ok=True)

    def _check_model_task(self, model_task: str | None) -> None:
        if model_task is not None and model_task != self.task:
            raise ValueError(
                f"Model task '{model_task}' does not match configured task '{self.task}'"
            )

    def infer(self, frame: ProcessedFrame) -> InferenceResult:
        """Infer from a stored processed image and persist its results."""
        if not isinstance(frame, ProcessedFrame):
            raise TypeError("InferencePipeline expects a ProcessedFrame")
        if not frame.processed_path.is_file():
            raise FileNotFoundError(
                f"Processed image does not exist: {frame.processed_path}"
            )

        predict_started_at = time.perf_counter()

        results = self.model.predict(
            source=str(frame.processed_path),
            device=self.device,
            imgsz=self.imgsz,
            conf=self.confidence,
            iou=self.iou,
            verbose=False,
            save=False,
        )

        logger.info(
            "model.predict took %.6f seconds",
            time.perf_counter() - predict_started_at,
        )
        if len(results) != 1:
            raise RuntimeError("Expected one inference result for one processed frame")

        # TensorRT is loaded lazily by the predictor; its metadata is available here.
        predictor = getattr(self.model, "predictor", None)
        backend = getattr(predictor, "model", None)
        self._check_model_task(getattr(backend, "task", None))
        model_result = results[0]
        instances = self._strategy.instances(model_result)
        annotated_path = self.annotated_dir / frame.metadata.filename
        json_path = self.results_dir / f"{Path(frame.metadata.filename).stem}.json"

        inference_result = InferenceResult(
            metadata=frame.metadata,
            model_path=self.model_path,
            processed_path=frame.processed_path,
            annotated_path=annotated_path,
            json_path=json_path,
            task=self.task,
            instances=instances,
        )
        serialized = self._serialize(inference_result)
        # Ultralytics returns plotted images in BGR channel order.
        plotted = model_result.plot()
        Image.fromarray(plotted[:, :, ::-1]).save(annotated_path, format="PNG")
        json_path.write_text(serialized, encoding="utf-8")
        return inference_result

    def _serialize(self, result: InferenceResult) -> str:
        record = {
            "frame_id": result.metadata.frame_id,
            "captured_at": result.metadata.captured_at.isoformat(),
            "model_path": str(result.model_path),
            "processed_path": str(result.processed_path),
            "annotated_path": str(result.annotated_path),
            "task": result.task,
            self._strategy.collection: [asdict(instance) for instance in result.instances],
        }
        return json.dumps(record, indent=2, allow_nan=False) + "\n"
