import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import onboard.inference as inference_module
from onboard import Detection, ImageAcquirer, ImagePipeline, InferencePipeline, Segment
from types import SimpleNamespace


class FakeTensor:
    def __init__(self, values) -> None:
        self.values = values

    def cpu(self):
        return self

    def tolist(self):
        return self.values


class FakeBoxes:
    def __init__(self, coordinates, confidences, class_ids) -> None:
        self.xyxy = FakeTensor(coordinates)
        self.conf = FakeTensor(confidences)
        self.cls = FakeTensor(class_ids)

    def __len__(self) -> int:
        return len(self.conf.values)


class FakeResult:
    def __init__(self, boxes: FakeBoxes | None, masks=None) -> None:
        self.boxes = boxes
        self.masks = masks
        self.names = {0: "weed", 1: "crop"}

    def plot(self):
        plotted = np.zeros((2, 3, 3), dtype=np.uint8)
        plotted[0, 0] = [10, 20, 30]
        return plotted


class FakeModel:
    def __init__(self, result: FakeResult) -> None:
        self.result = result
        self.calls = []

    def predict(self, **kwargs):
        self.calls.append(kwargs)
        return [self.result]


def processed_frame(tmp_path: Path):
    storage_root = tmp_path / "onboard"
    acquired = ImageAcquirer(storage_root).acquire(
        Image.new("RGB", (3, 2), (1, 2, 3)),
        datetime(2026, 10, 6, 12, tzinfo=UTC),
    )
    return ImagePipeline(storage_root=storage_root).process(acquired)


def install_fake_model(monkeypatch, result: FakeResult):
    constructed = []
    model = FakeModel(result)

    def fake_yolo(model_path: str, task: str):
        constructed.append((model_path, task))
        model.task = task
        return model

    monkeypatch.setattr("onboard.inference.yolo_class", lambda: fake_yolo)
    return model, constructed


def test_model_path_must_match_device_and_exist(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"requires a \.engine"):
        InferencePipeline(tmp_path / "model.pt", device="0", task="detect")
    with pytest.raises(ValueError, match=r"requires a \.pt"):
        InferencePipeline(tmp_path / "model.engine", device="cpu", task="detect")
    with pytest.raises(ValueError, match="Device must"):
        InferencePipeline(tmp_path / "model.pt", device="cuda", task="detect")
    with pytest.raises(FileNotFoundError, match="does not exist"):
        InferencePipeline(tmp_path / "missing.engine", task="detect")


def test_cpu_inference_loads_a_pt_checkpoint(monkeypatch, tmp_path: Path) -> None:
    checkpoint = tmp_path / "best.pt"
    checkpoint.touch()
    _, constructed = install_fake_model(monkeypatch, FakeResult(None))

    pipeline = InferencePipeline(checkpoint, device="cpu", storage_root=tmp_path / "onboard", task="detect")

    assert pipeline.model_path == checkpoint.resolve()
    assert constructed == [(str(checkpoint.resolve()), "detect")]


def test_infer_returns_and_stores_all_detections(monkeypatch, tmp_path: Path) -> None:
    frame = processed_frame(tmp_path)
    engine_path = tmp_path / "models" / "detector.engine"
    engine_path.parent.mkdir()
    engine_path.touch()
    boxes = FakeBoxes(
        [[1.0, 2.0, 10.0, 20.0], [3.5, 4.5, 11.5, 21.5]],
        [0.9, 0.75],
        [1.0, 0.0],
    )
    model, constructed = install_fake_model(monkeypatch, FakeResult(boxes))

    pipeline = InferencePipeline(
        engine_path,
        device="1",
        task="detect",
        imgsz=320,
        confidence=0.4,
        iou=0.6,
        storage_root=tmp_path / "onboard",
    )
    result = pipeline.infer(frame)

    assert constructed == [(str(engine_path.resolve()), "detect")]
    assert model.calls == [
        {
            "source": str(frame.processed_path),
            "device": "1",
            "imgsz": 320,
            "conf": 0.4,
            "iou": 0.6,
            "verbose": False,
            "save": False,
        }
    ]
    assert result.instances == (
        Detection(1.0, 2.0, 10.0, 20.0, 1, "crop", 0.9),
        Detection(3.5, 4.5, 11.5, 21.5, 0, "weed", 0.75),
    )
    assert (
        result.annotated_path
        == tmp_path / "onboard" / "annotated" / frame.metadata.filename
    )
    assert result.json_path == tmp_path / "onboard" / "detections" / (
        Path(frame.metadata.filename).stem + ".json"
    )
    assert result.annotated_path.is_file()
    with Image.open(result.annotated_path) as annotated:
        assert annotated.getpixel((0, 0)) == (30, 20, 10)

    record = json.loads(result.json_path.read_text(encoding="utf-8"))
    assert record == {
        "frame_id": 1,
        "captured_at": "2026-10-06T12:00:00+00:00",
        "model_path": str(engine_path.resolve()),
        "processed_path": str(frame.processed_path),
        "annotated_path": str(result.annotated_path),
        "task": "detect",
        "detections": [
            {
                "x_min": 1.0,
                "y_min": 2.0,
                "x_max": 10.0,
                "y_max": 20.0,
                "class_id": 1,
                "class_name": "crop",
                "confidence": 0.9,
            },
            {
                "x_min": 3.5,
                "y_min": 4.5,
                "x_max": 11.5,
                "y_max": 21.5,
                "class_id": 0,
                "class_name": "weed",
                "confidence": 0.75,
            },
        ],
    }


def test_infer_logs_only_model_predict_duration(
    monkeypatch, tmp_path: Path, caplog
) -> None:
    frame = processed_frame(tmp_path)
    engine_path = tmp_path / "model.engine"
    engine_path.touch()
    install_fake_model(monkeypatch, FakeResult(None))
    pipeline = InferencePipeline(engine_path, storage_root=tmp_path / "onboard", task="detect")
    clock_values = iter((1.0, 1.123456))
    monkeypatch.setattr(
        inference_module.time, "perf_counter", lambda: next(clock_values)
    )

    with caplog.at_level("INFO", logger=inference_module.__name__):
        pipeline.infer(frame)

    assert "model.predict took 0.123456 seconds" in caplog.text


@pytest.mark.parametrize("boxes", [None, FakeBoxes([], [], [])])
def test_infer_supports_frames_without_detections(
    monkeypatch, tmp_path: Path, boxes
) -> None:
    frame = processed_frame(tmp_path)
    engine_path = tmp_path / "model.engine"
    engine_path.touch()
    install_fake_model(monkeypatch, FakeResult(boxes))

    result = InferencePipeline(engine_path, storage_root=tmp_path / "onboard", task="detect").infer(
        frame
    )

    assert result.instances == ()
    assert json.loads(result.json_path.read_text(encoding="utf-8"))["detections"] == []


def test_inference_failure_keeps_acquired_images_without_outputs(
    monkeypatch, tmp_path: Path
) -> None:
    frame = processed_frame(tmp_path)
    engine_path = tmp_path / "model.engine"
    engine_path.touch()

    class FailingModel:
        def predict(self, **kwargs):
            raise RuntimeError("inference failed")

    monkeypatch.setattr(
        "onboard.inference.yolo_class",
        lambda: lambda model_path, task: FailingModel(),
    )
    pipeline = InferencePipeline(engine_path, storage_root=tmp_path / "onboard", task="detect")

    with pytest.raises(RuntimeError, match="inference failed"):
        pipeline.infer(frame)

    assert frame.processed_path.is_file()
    assert list(pipeline.annotated_dir.iterdir()) == []
    assert list(pipeline.results_dir.iterdir()) == []


@pytest.mark.parametrize(("suffix", "device"), [(".pt", "cpu"), (".engine", "0")])
def test_segment_returns_polygons_in_box_order(monkeypatch, tmp_path, suffix, device):
    checkpoint = tmp_path / f"best{suffix}"
    checkpoint.touch()
    frame = processed_frame(tmp_path)
    boxes = FakeBoxes([[0, 0, 2, 2], [1, 0, 3, 2]], [0.9, 0.8], [1, 0])
    first = ((0.0, 0.0), (1.5, 0.0), (0.0, 1.0))
    second = ((1.0, 0.0), (2.0, 0.0), (2.0, 1.0))
    masks = SimpleNamespace(xy=[np.array(first), np.array(second)])
    _, constructed = install_fake_model(monkeypatch, FakeResult(boxes, masks))

    result = InferencePipeline(
        checkpoint, device=device, storage_root=tmp_path, task="segment"
    ).infer(frame)

    assert constructed == [(str(checkpoint.resolve()), "segment")]
    assert result.task == "segment"
    assert result.instances == (
        Segment(0, 0, 2, 2, 1, "crop", 0.9, first),
        Segment(1, 0, 3, 2, 0, "weed", 0.8, second),
    )
    assert result.json_path.parent == tmp_path / "segments"
    assert result.annotated_path.is_file()
    record = json.loads(result.json_path.read_text())
    assert record["task"] == "segment"
    assert [entry["polygon"] for entry in record["segments"]] == [
        [list(point) for point in first],
        [list(point) for point in second],
    ]
    assert "detections" not in record


@pytest.mark.parametrize("has_box", [False, True])
def test_segment_distinguishes_empty_predictions_from_missing_masks(
    monkeypatch, tmp_path, has_box
):
    checkpoint = tmp_path / "best.pt"
    checkpoint.touch()
    frame = processed_frame(tmp_path)
    boxes = FakeBoxes([[0, 0, 1, 1]], [0.9], [0]) if has_box else None
    install_fake_model(monkeypatch, FakeResult(boxes))
    pipeline = InferencePipeline(checkpoint, device="cpu", storage_root=tmp_path, task="segment")
    if has_box:
        with pytest.raises(ValueError, match="one mask per box"):
            pipeline.infer(frame)
        assert not list(pipeline.results_dir.iterdir())
        assert not list(pipeline.annotated_dir.iterdir())
    else:
        result = pipeline.infer(frame)
        assert result.instances == ()
        assert json.loads(result.json_path.read_text())["segments"] == []


def test_checkpoint_task_must_match_configuration(monkeypatch, tmp_path):
    checkpoint = tmp_path / "best.pt"
    checkpoint.touch()
    monkeypatch.setattr(
        inference_module, "yolo_class", lambda: lambda *args, **kwargs: SimpleNamespace(task="segment")
    )
    with pytest.raises(ValueError, match="Model task 'segment'.*'detect'"):
        InferencePipeline(checkpoint, device="cpu", storage_root=tmp_path, task="detect")


def test_engine_backend_task_must_match_configuration(monkeypatch, tmp_path):
    checkpoint = tmp_path / "best.engine"
    checkpoint.touch()
    frame = processed_frame(tmp_path)
    model, _ = install_fake_model(monkeypatch, FakeResult(None))
    model.predictor = SimpleNamespace(model=SimpleNamespace(task="detect"))
    pipeline = InferencePipeline(checkpoint, storage_root=tmp_path, task="segment")
    with pytest.raises(ValueError, match="Model task 'detect'.*'segment'"):
        pipeline.infer(frame)
    assert not list(pipeline.results_dir.iterdir())
