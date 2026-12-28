from datetime import UTC, datetime
from pathlib import Path
from threading import Event, current_thread

import pytest
from PIL import Image

import onboard.orchestrator as orchestrator_module
from onboard import OnboardOrchestrator, OrchestrationResult, StreamFrame


def install_fake_stages(monkeypatch, events: list[object], outputs: tuple[object, ...]):
    acquired, processed, inferred, vari = outputs

    class FakeAcquirer:
        def __init__(self, storage_root):
            events.append(("construct_acquirer", storage_root))

        def acquire(self, image, captured_at):
            events.append(("acquire", image, captured_at))
            return acquired

    class FakeProcessor:
        def __init__(self, processors=(), storage_root="data/onboard"):
            events.append(("construct_processor", tuple(processors), storage_root))

        def process(self, frame):
            events.append(("process", frame))
            return processed

    class FakeInference:
        def __init__(self, **settings):
            events.append(("construct_inference", settings))

        def infer(self, frame):
            events.append(("infer", frame))
            return inferred

    class FakeVari:
        def __init__(self, storage_root):
            events.append(("construct_vari", storage_root))

        def compute(self, result):
            events.append(("compute", result))
            return vari

    monkeypatch.setattr(orchestrator_module, "ImageAcquirer", FakeAcquirer)
    monkeypatch.setattr(orchestrator_module, "ImagePipeline", FakeProcessor)
    monkeypatch.setattr(orchestrator_module, "InferencePipeline", FakeInference)
    monkeypatch.setattr(orchestrator_module, "VariCalculator", FakeVari)


def test_orchestrator_constructs_and_runs_stages_in_order(monkeypatch, tmp_path: Path):
    events: list[object] = []
    outputs = (object(), object(), object(), object())
    install_fake_stages(monkeypatch, events, outputs)
    model_path = tmp_path / "model.engine"
    image = Image.new("RGB", (1, 1))
    captured_at = datetime(2026, 10, 15, tzinfo=UTC)

    orchestrator = OnboardOrchestrator(
        model_path,
        storage_root=tmp_path,
        device="1",
        task="segment",
        imgsz=320,
        confidence=0.4,
        iou=0.6,
    )
    result = orchestrator.run(image, captured_at)

    assert events == [
        ("construct_acquirer", tmp_path),
        ("construct_processor", (), tmp_path),
        (
            "construct_inference",
            {
                "model_path": model_path,
                "device": "1",
                "task": "segment",
                "imgsz": 320,
                "confidence": 0.4,
                "iou": 0.6,
                "storage_root": tmp_path,
            },
        ),
        ("construct_vari", tmp_path),
        ("acquire", image, captured_at),
        ("process", outputs[0]),
        ("infer", outputs[1]),
        ("compute", outputs[2]),
    ]
    assert result == OrchestrationResult(*outputs)


def test_orchestrator_stops_when_a_stage_fails(monkeypatch, tmp_path: Path):
    events: list[object] = []
    outputs = (object(), object(), object(), object())
    install_fake_stages(monkeypatch, events, outputs)
    orchestrator = OnboardOrchestrator(tmp_path / "model.engine", tmp_path, task="detect")

    def fail(frame):
        events.append(("infer_failed", frame))
        raise RuntimeError("inference failed")

    orchestrator.inference.infer = fail
    image = Image.new("RGB", (1, 1))

    with pytest.raises(RuntimeError, match="inference failed"):
        orchestrator.run(image)

    assert events[-3:] == [
        ("acquire", image, None),
        ("process", outputs[0]),
        ("infer_failed", outputs[1]),
    ]
    assert not any(event[0] == "compute" for event in events)


def test_orchestrator_runs_stream_synchronously_when_requested(
    monkeypatch, tmp_path: Path
):
    events: list[object] = []
    outputs = (object(), object(), object(), object())
    install_fake_stages(monkeypatch, events, outputs)
    orchestrator = OnboardOrchestrator(tmp_path / "model.engine", tmp_path, task="detect")
    first = Image.new("RGB", (1, 1), "red")
    second = Image.new("RGB", (1, 1), "blue")
    first_time = datetime(2026, 10, 20, 12, tzinfo=UTC)
    second_time = datetime(2026, 10, 20, 13, tzinfo=UTC)
    frames = (
        StreamFrame(first, first_time, tmp_path / "first.png"),
        StreamFrame(second, second_time, tmp_path / "second.png"),
    )

    results = list(orchestrator.run_stream(frames, threaded=False))

    assert results == [OrchestrationResult(*outputs), OrchestrationResult(*outputs)]
    assert events[-8:] == [
        ("acquire", first, first_time),
        ("process", outputs[0]),
        ("infer", outputs[1]),
        ("compute", outputs[2]),
        ("acquire", second, second_time),
        ("process", outputs[0]),
        ("infer", outputs[1]),
        ("compute", outputs[2]),
    ]


def test_threaded_stream_overlaps_frames_with_one_worker_per_stage(
    monkeypatch, tmp_path: Path
):
    second_acquired = Event()
    stage_threads: dict[str, set[str]] = {
        "acquire": set(),
        "process": set(),
        "infer": set(),
        "vari": set(),
    }

    class FakeAcquirer:
        def __init__(self, storage_root):
            pass

        def acquire(self, image, captured_at):
            stage_threads["acquire"].add(current_thread().name)
            value = image.getpixel((0, 0))
            if value == (0, 0, 255):
                second_acquired.set()
            return value

    class FakeProcessor:
        def __init__(self, processors=(), storage_root="data/onboard"):
            pass

        def process(self, frame):
            stage_threads["process"].add(current_thread().name)
            if frame == (255, 0, 0):
                assert second_acquired.wait(timeout=1)
            return ("processed", frame)

    class FakeInference:
        def __init__(self, **settings):
            pass

        def infer(self, frame):
            stage_threads["infer"].add(current_thread().name)
            return ("inferred", frame)

    class FakeVari:
        def __init__(self, storage_root):
            pass

        def compute(self, result):
            stage_threads["vari"].add(current_thread().name)
            return ("vari", result)

    monkeypatch.setattr(orchestrator_module, "ImageAcquirer", FakeAcquirer)
    monkeypatch.setattr(orchestrator_module, "ImagePipeline", FakeProcessor)
    monkeypatch.setattr(orchestrator_module, "InferencePipeline", FakeInference)
    monkeypatch.setattr(orchestrator_module, "VariCalculator", FakeVari)
    orchestrator = OnboardOrchestrator(tmp_path / "model.engine", tmp_path, task="detect")
    frames = (
        StreamFrame(Image.new("RGB", (1, 1), "red"), datetime.now(UTC), tmp_path / "1.png"),
        StreamFrame(Image.new("RGB", (1, 1), "blue"), datetime.now(UTC), tmp_path / "2.png"),
    )

    results = list(orchestrator.run_stream(frames))

    assert [result.acquired_frame for result in results] == [
        (255, 0, 0),
        (0, 0, 255),
    ]
    assert stage_threads == {
        "acquire": {"onboard-acquisition"},
        "process": {"onboard-processing"},
        "infer": {"onboard-inference"},
        "vari": {"onboard-vari"},
    }


def test_threaded_stream_propagates_stage_failure_and_stops_workers(
    monkeypatch, tmp_path: Path
):
    events: list[object] = []
    outputs = (object(), object(), object(), object())
    install_fake_stages(monkeypatch, events, outputs)
    orchestrator = OnboardOrchestrator(tmp_path / "model.engine", tmp_path, task="detect")

    def fail(frame):
        raise RuntimeError("inference failed")

    orchestrator.inference.infer = fail
    frame = StreamFrame(Image.new("RGB", (1, 1)), datetime.now(UTC), tmp_path / "1.png")

    with pytest.raises(RuntimeError, match="inference failed"):
        list(orchestrator.run_stream((frame,)))

    assert not any(event[0] == "compute" for event in events)


def test_orchestrator_logs_run_and_average_stage_timings(
    monkeypatch, tmp_path: Path, caplog
):
    events: list[object] = []
    outputs = (object(), object(), object(), object())
    install_fake_stages(monkeypatch, events, outputs)
    orchestrator = OnboardOrchestrator(tmp_path / "model.engine", tmp_path, task="detect")
    frame = StreamFrame(
        Image.new("RGB", (1, 1)),
        datetime(2026, 10, 20, 12, tzinfo=UTC),
        tmp_path / "image.png",
    )
    clock_values = iter((0, 1, 3, 4, 7, 8, 12, 13, 18, 25))
    monkeypatch.setattr(
        orchestrator_module.time, "perf_counter", lambda: next(clock_values)
    )

    with caplog.at_level("INFO", logger=orchestrator_module.__name__):
        list(orchestrator.run_stream((frame,)))

    assert "images=1 total_seconds=25.000" in caplog.text
    assert "avg_acquiring_seconds=2.000" in caplog.text
    assert "avg_processing_seconds=3.000" in caplog.text
    assert "avg_inferring_seconds=4.000" in caplog.text
    assert "avg_vari_computation_seconds=5.000" in caplog.text
    assert "avg_image_seconds=25.000" in caplog.text


def test_orchestrator_logs_empty_run_without_per_image_averages(
    monkeypatch, tmp_path: Path, caplog
):
    install_fake_stages(monkeypatch, [], (object(), object(), object(), object()))
    orchestrator = OnboardOrchestrator(tmp_path / "model.engine", tmp_path, task="detect")

    with caplog.at_level("INFO", logger=orchestrator_module.__name__):
        list(orchestrator.run_stream(()))

    assert "images=0" in caplog.text
    assert "per-image averages unavailable" in caplog.text
