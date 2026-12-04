"""Run the onboard image pipeline from acquisition through VARI."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable, Iterator

from PIL import Image

from .acquisition import AcquiredFrame, ImageAcquirer
from .inference import InferencePipeline, InferenceResult
from .processing import ImagePipeline, ProcessedFrame
from .sources import StreamFrame
from .vari import VariCalculator, VariResult

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class OrchestrationResult:
    acquired_frame: AcquiredFrame
    processed_frame: ProcessedFrame
    inference_result: InferenceResult
    vari_result: VariResult


@dataclass(frozen=True, slots=True)
class _StageTimings:
    acquiring: float
    processing: float
    inferring: float
    vari_computation: float


class OnboardOrchestrator:
    """Construct and run each stage of the onboard image pipeline."""

    def __init__(
        self,
        model_path: str | Path,
        storage_root: str | Path = "data/onboard",
        device: str = "0",
        imgsz: int = 640,
        confidence: float = 0.25,
        iou: float = 0.7,
    ) -> None:
        self.acquirer = ImageAcquirer(storage_root)
        self.processor = ImagePipeline(storage_root=storage_root)
        # TODO: Add image-processing steps to self.processor here.
        self.inference = InferencePipeline(
            model_path=model_path,
            device=device,
            imgsz=imgsz,
            confidence=confidence,
            iou=iou,
            storage_root=storage_root,
        )
        self.vari = VariCalculator(storage_root)

        # TODO: Run independent frames concurrently when the pipeline requires it.

    def run(
        self,
        image: Image.Image,
        captured_at: datetime | None = None,
    ) -> OrchestrationResult:
        result, _ = self._run_with_timings(image, captured_at)
        return result

    def _run_with_timings(
        self,
        image: Image.Image,
        captured_at: datetime | None = None,
    ) -> tuple[OrchestrationResult, _StageTimings]:
        started_at = time.perf_counter()
        acquired_frame = self.acquirer.acquire(image, captured_at)
        acquiring = time.perf_counter() - started_at

        started_at = time.perf_counter()
        processed_frame = self.processor.process(acquired_frame)
        processing = time.perf_counter() - started_at

        started_at = time.perf_counter()
        inference_result = self.inference.infer(processed_frame)
        inferring = time.perf_counter() - started_at

        started_at = time.perf_counter()
        vari_result = self.vari.compute(inference_result)
        vari_computation = time.perf_counter() - started_at

        return (
            OrchestrationResult(
                acquired_frame=acquired_frame,
                processed_frame=processed_frame,
                inference_result=inference_result,
                vari_result=vari_result,
            ),
            _StageTimings(
                acquiring=acquiring,
                processing=processing,
                inferring=inferring,
                vari_computation=vari_computation,
            ),
        )

    def run_stream(
        self,
        frames: Iterable[StreamFrame],
    ) -> Iterator[OrchestrationResult]:
        """Process input frames sequentially until the source is exhausted."""
        started_at = time.perf_counter()
        frame_count = 0
        totals = _StageTimings(0.0, 0.0, 0.0, 0.0)
        for frame in frames:
            result, timings = self._run_with_timings(frame.image, frame.captured_at)
            frame_count += 1
            totals = _StageTimings(
                acquiring=totals.acquiring + timings.acquiring,
                processing=totals.processing + timings.processing,
                inferring=totals.inferring + timings.inferring,
                vari_computation=totals.vari_computation + timings.vari_computation,
            )
            yield result

        total_duration = time.perf_counter() - started_at
        if frame_count:
            logger.info(
                "Onboard run complete: images=%d total_seconds=%.3f "
                "avg_acquiring_seconds=%.3f avg_processing_seconds=%.3f "
                "avg_inferring_seconds=%.3f avg_vari_computation_seconds=%.3f "
                "avg_image_seconds=%.3f",
                frame_count,
                total_duration,
                totals.acquiring / frame_count,
                totals.processing / frame_count,
                totals.inferring / frame_count,
                totals.vari_computation / frame_count,
                total_duration / frame_count,
            )
        else:
            logger.info(
                "Onboard run complete: images=0 total_seconds=%.3f; "
                "per-image averages unavailable",
                total_duration,
            )
