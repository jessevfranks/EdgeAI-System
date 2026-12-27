from pathlib import Path

import pytest

from model_development.config import (
    ExperimentConfig,
    load_hyperparameters,
    model_checkpoint,
    validate_device_available,
)


def _dataset(tmp_path: Path) -> Path:
    path = tmp_path / "dataset.yaml"
    path.write_text("train: train\nval: val\nnames: [target]\n", encoding="utf-8")
    return path


@pytest.mark.parametrize("model", ["yolov8", "yolo26"])
@pytest.mark.parametrize("scale", ["n", "s", "m", "l", "x"])
def test_model_checkpoint(model: str, scale: str) -> None:
    suffix = "-seg" if model == "yolo26" else ""
    expected = Path(__file__).resolve().parents[2] / "weights" / f"{model}{scale}{suffix}.pt"
    assert model_checkpoint(model, scale) == str(expected)


def test_invalid_scale_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown model scale"):
        model_checkpoint("yolov8", "xxl")


def test_invalid_model_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown model"):
        model_checkpoint("yolo99", "n")


def test_config_round_trip(tmp_path: Path) -> None:
    config = ExperimentConfig(
        action="tune",
        name="test",
        data=str(_dataset(tmp_path)),
        description="  compare longer tuning  ",
        model="yolo26",
        scale="s",
    )
    restored = ExperimentConfig.from_dict(config.to_dict())
    assert restored == config
    assert Path(restored.checkpoint).name == "yolo26s-seg.pt"
    assert restored.description == "compare longer tuning"


def test_missing_dataset_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Dataset does not exist"):
        ExperimentConfig(action="train", name="test", data=str(tmp_path / "missing.yaml"))


def test_device_values_and_availability(tmp_path: Path, monkeypatch) -> None:
    dataset = str(_dataset(tmp_path))
    cpu = ExperimentConfig(action="train", name="Jesse's laptop", data=dataset)
    assert cpu.yolo_args()["device"] == "cpu"

    with pytest.raises(ValueError, match="Device must be"):
        ExperimentConfig(action="train", name="test", data=dataset, device="jesselaptop")

    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    monkeypatch.setattr("torch.cuda.device_count", lambda: 0)
    with pytest.raises(ValueError, match="CUDA device 0 is unavailable"):
        validate_device_available("0")

    monkeypatch.setattr("torch.cuda.is_available", lambda: True)
    monkeypatch.setattr("torch.cuda.device_count", lambda: 1)
    gpu = ExperimentConfig(action="train", name="test", data=dataset, device="0")
    validate_device_available(gpu.device)
    assert gpu.yolo_args()["device"] == "0"


def test_evaluation_requires_checkpoint(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Checkpoint does not exist"):
        ExperimentConfig(action="evaluate", name="test", data=str(_dataset(tmp_path)))


def test_load_hyperparameters_yaml(tmp_path: Path) -> None:
    path = tmp_path / "best_hyperparameters.yaml"
    path.write_text("lr0: 0.00974\nmomentum: 0.937\n", encoding="utf-8")

    values = load_hyperparameters(path)
    config = ExperimentConfig(
        action="train",
        name="tuned",
        data=str(_dataset(tmp_path)),
        hyperparameters=values,
    )

    assert values == {"lr0": 0.00974, "momentum": 0.937}
    assert config.yolo_args()["lr0"] == 0.00974


def test_load_hyperparameters_rejects_non_mapping_yaml(tmp_path: Path) -> None:
    path = tmp_path / "hyperparameters.yaml"
    path.write_text("- lr0\n- momentum\n", encoding="utf-8")

    with pytest.raises(ValueError, match="must contain a mapping"):
        load_hyperparameters(path)
