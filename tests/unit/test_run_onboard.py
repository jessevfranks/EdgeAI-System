from pathlib import Path
from types import SimpleNamespace

import pytest

import onboard
from scripts import run_onboard


@pytest.mark.parametrize(
    ("extra_arguments", "expected_threaded"),
    [([], True), (["--synchronous"], False)],
)
def test_test_images_command_runs_directory_source(
    monkeypatch,
    tmp_path: Path,
    capsys,
    extra_arguments: list[str],
    expected_threaded: bool,
) -> None:
    events: list[object] = []
    config = SimpleNamespace(
        model="model.pt",
        input_directory=tmp_path,
        storage_root="data/onboard",
        device="cpu",
        task="segment",
        imgsz=320,
        confidence=0.4,
        iou=0.6,
        fps=3,
    )

    class FakeConfig:
        @classmethod
        def from_yaml(cls, path):
            events.append(("config", path))
            return config

    class FakeSource:
        def __init__(self, directory, fps):
            events.append(("source", directory, fps))

    class FakeOrchestrator:
        def __init__(self, **settings):
            events.append(("orchestrator", settings))

        def run_stream(self, source, *, threaded=True):
            events.append(("run_stream", source, threaded))
            yield SimpleNamespace(
                acquired_frame=SimpleNamespace(metadata=SimpleNamespace(frame_id=7)),
                inference_result=SimpleNamespace(instances=(object(), object())),
            )

    monkeypatch.setattr(onboard, "OnboardConfig", FakeConfig)
    monkeypatch.setattr(onboard, "PacedImageDirectory", FakeSource)
    monkeypatch.setattr(onboard, "OnboardOrchestrator", FakeOrchestrator)
    config_path = tmp_path / "settings.yaml"

    exit_code = run_onboard.main(
        ["test-images", "--config", str(config_path), *extra_arguments]
    )

    assert exit_code == 0
    assert events[:3] == [
        ("config", config_path),
        ("source", tmp_path, 3),
        (
            "orchestrator",
            {
                "model_path": "model.pt",
                "storage_root": "data/onboard",
                "device": "cpu",
                "task": "segment",
                "imgsz": 320,
                "confidence": 0.4,
                "iou": 0.6,
            },
        ),
    ]
    assert events[3][0] == "run_stream"
    assert events[3][2] is expected_threaded
    assert capsys.readouterr().out == "Processed frame 7: 2 instances\n"


def test_test_images_command_treats_keyboard_interrupt_as_clean_stop(
    monkeypatch, tmp_path: Path, capsys
) -> None:
    config = SimpleNamespace(
        model="model.pt",
        input_directory=tmp_path,
        storage_root="data/onboard",
        device="cpu",
        task="segment",
        imgsz=320,
        confidence=0.4,
        iou=0.6,
        fps=3,
    )

    monkeypatch.setattr(
        onboard.OnboardConfig,
        "from_yaml",
        classmethod(lambda cls, path: config),
    )
    monkeypatch.setattr(onboard, "PacedImageDirectory", lambda directory, fps: object())

    class InterruptedOrchestrator:
        def __init__(self, **settings):
            pass

        def run_stream(self, source, *, threaded=True):
            raise KeyboardInterrupt

    monkeypatch.setattr(onboard, "OnboardOrchestrator", InterruptedOrchestrator)

    exit_code = run_onboard.main(["test-images"])

    assert exit_code == 0
    assert capsys.readouterr().out == "Stopped.\n"
