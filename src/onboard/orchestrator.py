"""Run the onboard image pipeline from acquisition through VARI."""

from __future__ import annotations

import logging
import time
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from queue import Empty, Full, Queue
from threading import Event, Thread

from PIL import Image

from .acquisition import AcquiredFrame, ImageAcquirer
from .config import InferenceTask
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


@dataclass(frozen=True, slots=True)
class _AcquiredWork:
    acquired_frame: AcquiredFrame
    acquiring: float


@dataclass(frozen=True, slots=True)
class _ProcessedWork:
    acquired_frame: AcquiredFrame
    processed_frame: ProcessedFrame
    acquiring: float
    processing: float


@dataclass(frozen=True, slots=True)
class _InferredWork:
    acquired_frame: AcquiredFrame
    processed_frame: ProcessedFrame
    inference_result: InferenceResult
    acquiring: float
    processing: float
    inferring: float


@dataclass(frozen=True, slots=True)
class _CompletedWork:
    result: OrchestrationResult
    timings: _StageTimings


@dataclass(frozen=True, slots=True)
class _PipelineFailure:
    error: Exception


_END = object()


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
        *,
        task: InferenceTask,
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
            task=task,
        )
        self.vari = VariCalculator(storage_root)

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
        *,
        threaded: bool = True,
    ) -> Iterator[OrchestrationResult]:
        """Process an ordered stream, using one worker per stage by default."""
        started_at = time.perf_counter()
        frame_count = 0
        totals = _StageTimings(0.0, 0.0, 0.0, 0.0)
        pipeline = self._run_stream_threaded if threaded else self._run_stream_synchronous
        for result, timings in pipeline(frames):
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
                "Onboard run complete: mode=%s images=%d total_seconds=%.3f "
                "avg_acquiring_seconds=%.3f avg_processing_seconds=%.3f "
                "avg_inferring_seconds=%.3f avg_vari_computation_seconds=%.3f "
                "avg_image_seconds=%.3f throughput_fps=%.3f",
                "threaded" if threaded else "synchronous",
                frame_count,
                total_duration,
                totals.acquiring / frame_count,
                totals.processing / frame_count,
                totals.inferring / frame_count,
                totals.vari_computation / frame_count,
                total_duration / frame_count,
                frame_count / total_duration if total_duration else float("inf"),
            )
        else:
            logger.info(
                "Onboard run complete: mode=%s images=0 total_seconds=%.3f; "
                "per-image averages unavailable",
                "threaded" if threaded else "synchronous",
                total_duration,
            )

    def _run_stream_synchronous(
        self,
        frames: Iterable[StreamFrame],
    ) -> Iterator[tuple[OrchestrationResult, _StageTimings]]:
        for frame in frames:
            yield self._run_with_timings(frame.image, frame.captured_at)

    def _run_stream_threaded(
        self,
        frames: Iterable[StreamFrame],
    ) -> Iterator[tuple[OrchestrationResult, _StageTimings]]:
        acquired_queue: Queue[object] = Queue(maxsize=1)
        processed_queue: Queue[object] = Queue(maxsize=1)
        inferred_queue: Queue[object] = Queue(maxsize=1)
        completed_queue: Queue[object] = Queue(maxsize=1)
        stop = Event()

        def put(queue: Queue[object], item: object) -> bool:
            while not stop.is_set():
                try:
                    queue.put(item, timeout=0.1)
                    return True
                except Full:
                    continue
            return False

        def fail(error: Exception) -> None:
            put(completed_queue, _PipelineFailure(error))
            stop.set()

        def acquire() -> None:
            try:
                for frame in frames:
                    started_at = time.perf_counter()
                    acquired_frame = self.acquirer.acquire(
                        frame.image, frame.captured_at
                    )
                    if not put(
                        acquired_queue,
                        _AcquiredWork(
                            acquired_frame,
                            time.perf_counter() - started_at,
                        ),
                    ):
                        return
                put(acquired_queue, _END)
            except Exception as error:  # noqa: BLE001 - re-raised in the caller
                fail(error)

        def process() -> None:
            try:
                while not stop.is_set():
                    try:
                        item = acquired_queue.get(timeout=0.1)
                    except Empty:
                        continue
                    if item is _END:
                        put(processed_queue, _END)
                        return
                    assert isinstance(item, _AcquiredWork)
                    started_at = time.perf_counter()
                    processed_frame = self.processor.process(item.acquired_frame)
                    if not put(
                        processed_queue,
                        _ProcessedWork(
                            item.acquired_frame,
                            processed_frame,
                            item.acquiring,
                            time.perf_counter() - started_at,
                        ),
                    ):
                        return
            except Exception as error:  # noqa: BLE001 - re-raised in the caller
                fail(error)

        def infer() -> None:
            try:
                while not stop.is_set():
                    try:
                        item = processed_queue.get(timeout=0.1)
                    except Empty:
                        continue
                    if item is _END:
                        put(inferred_queue, _END)
                        return
                    assert isinstance(item, _ProcessedWork)
                    started_at = time.perf_counter()
                    inference_result = self.inference.infer(item.processed_frame)
                    if not put(
                        inferred_queue,
                        _InferredWork(
                            item.acquired_frame,
                            item.processed_frame,
                            inference_result,
                            item.acquiring,
                            item.processing,
                            time.perf_counter() - started_at,
                        ),
                    ):
                        return
            except Exception as error:  # noqa: BLE001 - re-raised in the caller
                fail(error)

        def compute_vari() -> None:
            try:
                while not stop.is_set():
                    try:
                        item = inferred_queue.get(timeout=0.1)
                    except Empty:
                        continue
                    if item is _END:
                        put(completed_queue, _END)
                        return
                    assert isinstance(item, _InferredWork)
                    started_at = time.perf_counter()
                    vari_result = self.vari.compute(item.inference_result)
                    if not put(
                        completed_queue,
                        _CompletedWork(
                            OrchestrationResult(
                                item.acquired_frame,
                                item.processed_frame,
                                item.inference_result,
                                vari_result,
                            ),
                            _StageTimings(
                                item.acquiring,
                                item.processing,
                                item.inferring,
                                time.perf_counter() - started_at,
                            ),
                        ),
                    ):
                        return
            except Exception as error:  # noqa: BLE001 - re-raised in the caller
                fail(error)

        workers = (
            Thread(target=acquire, name="onboard-acquisition"),
            Thread(target=process, name="onboard-processing"),
            Thread(target=infer, name="onboard-inference"),
            Thread(target=compute_vari, name="onboard-vari"),
        )
        for worker in workers:
            worker.start()

        try:
            while True:
                item = completed_queue.get()
                if item is _END:
                    return
                if isinstance(item, _PipelineFailure):
                    raise item.error
                assert isinstance(item, _CompletedWork)
                yield item.result, item.timings
        finally:
            stop.set()
            for worker in workers:
                worker.join()
