"""Configuration for one YOLO experiment."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

MODEL_SCALES = ("n", "s", "m", "l", "x")
MODEL_FAMILIES = {"yolov8": "YOLOv8", "yolo26": "YOLO26 Segmentation"}
LEGACY_MODEL = "yolov8"
MODEL_WEIGHTS_DIR = Path(__file__).resolve().parents[2] / "weights"


def model_checkpoint(model: str, scale: str) -> str:
    if model not in MODEL_FAMILIES:
        raise ValueError(f"Unknown model: {model}")
    if scale not in MODEL_SCALES:
        raise ValueError(f"Unknown model scale: {scale}")
    suffix = "-seg" if model == "yolo26" else ""
    return str(MODEL_WEIGHTS_DIR / f"{model}{scale}{suffix}.pt")


def available_devices() -> list[str]:
    import torch

    gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    return ["cpu", *(str(index) for index in range(gpu_count))]


def validate_device_available(device: str) -> None:
    if device == "cpu":
        return
    available = available_devices()
    missing = [index for index in device.split(",") if index not in available]
    if missing:
        raise ValueError(
            f"CUDA device {', '.join(missing)} is unavailable. "
            f"Choose one of: {', '.join(available)}"
        )


def load_hyperparameters(path: str | Path) -> dict[str, Any]:
    yaml_path = Path(path).expanduser().resolve()
    if not yaml_path.is_file():
        raise ValueError(f"Hyperparameters file does not exist: {yaml_path}")

    with yaml_path.open(encoding="utf-8") as file:
        values = yaml.safe_load(file)
    if not isinstance(values, dict) or not all(isinstance(key, str) for key in values):
        raise ValueError("Hyperparameters YAML must contain a mapping with string keys")
    return values


@dataclass(slots=True)
class ExperimentConfig:
    action: str
    name: str
    data: str
    description: str = ""
    model: str = "yolo26"
    scale: str = "n"
    device: str = "cpu"
    imgsz: int = 640
    batch: int = 8
    epochs: int = 30
    iterations: int = 10 # used for hyperparameter tuning, irrelevant for training/evaluation
    split: str = "test"
    weights: str = ""
    hyperparameters: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.action not in {"train", "tune", "evaluate"}:
            raise ValueError(f"Unknown experiment action: {self.action}")
        if not self.name.strip():
            raise ValueError("Experiment name cannot be empty")
        self.description = self.description.strip()
        self.model = self.model.strip().lower()
        model_checkpoint(self.model, self.scale) # validate model and scale
        self.device = self.device.strip().lower()
        if self.device != "cpu" and not all(
            part.isdecimal() for part in self.device.split(",")
        ):
            raise ValueError("Device must be 'cpu' or a CUDA index such as '0'")
        if not Path(self.data).expanduser().is_file():
            raise ValueError(f"Dataset does not exist: {self.data}")
        if self.imgsz < 32 or self.batch < 1 or self.epochs < 1 or self.iterations < 1:
            raise ValueError("Image size, batch, epochs, and iterations must be positive")
        if self.split not in {"val", "test"}:
            raise ValueError("Evaluation split must be 'val' or 'test'")
        if self.action == "evaluate" and not Path(self.weights).expanduser().is_file():
            raise ValueError(f"Checkpoint does not exist: {self.weights}")

    @property
    def checkpoint(self) -> str:
        return self.weights or model_checkpoint(self.model, self.scale)

    def yolo_args(self) -> dict[str, Any]:
        args = {
            "data": self.data,
            "imgsz": self.imgsz,
            "batch": self.batch,
            "device": self.device,
        }
        if self.action != "evaluate":
            args["epochs"] = self.epochs
        args.update(self.hyperparameters)
        return args

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> ExperimentConfig:
        if values.get("model") is None:
            values = {**values, "model": LEGACY_MODEL}
        return cls(**values)
