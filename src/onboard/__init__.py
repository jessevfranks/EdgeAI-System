"""Onboard RGB image acquisition and processing."""

from .acquisition import AcquiredFrame, FrameMetadata, ImageAcquirer
from .config import OnboardConfig
from .sources import PacedImageDirectory, StreamFrame
from .inference import Detection, InferencePipeline, InferenceResult, Segment
from .orchestrator import OnboardOrchestrator, OrchestrationResult
from .processing import ImagePipeline, ImageProcessor, ProcessedFrame
from .vari import InstanceVari, VariCalculator, VariResult

__all__ = [
    "AcquiredFrame",
    "Detection",
    "InstanceVari",
    "FrameMetadata",
    "ImageAcquirer",
    "ImagePipeline",
    "ImageProcessor",
    "InferencePipeline",
    "InferenceResult",
    "OnboardOrchestrator",
    "OnboardConfig",
    "OrchestrationResult",
    "PacedImageDirectory",
    "ProcessedFrame",
    "Segment",
    "StreamFrame",
    "VariCalculator",
    "VariResult",
]
