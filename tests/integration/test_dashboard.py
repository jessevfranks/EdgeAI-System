import os
from pathlib import Path
from types import SimpleNamespace

import torch
from streamlit.testing.v1 import AppTest

from model_development.config import ExperimentConfig
from model_development.dashboard import (
    _evaluation_config,
    _experiment_actions,
    _progress_percent,
    _promoted_config,
    _start_worker,
    _stop_worker,
)
from model_development.storage import ExperimentStorage


def _dataset(tmp_path: Path) -> Path:
    path = tmp_path / "dataset.yaml"
    path.write_text("train: train\nval: val\ntest: test\nnames: [target]\n", encoding="utf-8")
    return path


def test_dashboard_pages_render() -> None:
    dashboard = Path(__file__).resolve().parents[2] / "src" / "model_development" / "dashboard.py"
    app = AppTest.from_file(str(dashboard)).run(timeout=20)
    assert not app.exception
    assert app.title[0].value == "EdgeAI YOLO Experiments"
    assert any(widget.label == "Description" for widget in app.text_input)
    model = next(widget for widget in app.selectbox if widget.label == "Model")
    assert model.options == ["YOLOv8", "YOLO26 Segmentation"]
    assert model.value == "yolov8"
    app.sidebar.radio[0].set_value("Experiments")
    app.run(timeout=20)
    assert not app.exception


def test_device_options_follow_available_gpus(monkeypatch) -> None:
    dashboard = Path(__file__).resolve().parents[2] / "src" / "model_development" / "dashboard.py"
    for gpu_count, expected in ((0, ["CPU"]), (1, ["CPU", "GPU 0"])):
        monkeypatch.setattr(torch.cuda, "is_available", lambda count=gpu_count: count > 0)
        monkeypatch.setattr(torch.cuda, "device_count", lambda count=gpu_count: count)
        app = AppTest.from_file(str(dashboard)).run(timeout=20)
        assert not app.exception
        device = next(widget for widget in app.selectbox if widget.label == "Device")
        assert device.options == expected
        assert device.value == "cpu"


def test_completed_run_configs_are_simple(tmp_path: Path) -> None:
    storage = ExperimentStorage(tmp_path / "experiments.sqlite3")
    tuning = storage.create_experiment(
        ExperimentConfig(
            action="tune",
            name="tune",
            data=str(_dataset(tmp_path)),
            model="yolo26",
            epochs=20,
        )
    )
    promoted = _promoted_config(tuning, {"hyperparameters": {"lr0": 0.005}})
    assert promoted.action == "train"
    assert promoted.model == "yolo26"
    assert promoted.epochs == 300
    assert promoted.hyperparameters == {"lr0": 0.005}

    checkpoint = tmp_path / "best.pt"
    checkpoint.write_bytes(b"best")
    evaluation = _evaluation_config(tuning, str(checkpoint), "test")
    assert evaluation.action == "evaluate"
    assert evaluation.model == "yolo26"
    assert evaluation.weights == str(checkpoint)


def test_start_worker_creates_log(tmp_path: Path, monkeypatch) -> None:
    storage = ExperimentStorage(tmp_path / "experiments.sqlite3")
    record = storage.create_experiment(
        ExperimentConfig(action="train", name="train", data=str(_dataset(tmp_path)))
    )
    launched = {}

    def fake_popen(*args, **kwargs):
        launched.update(kwargs)
        return SimpleNamespace(pid=123)

    monkeypatch.setattr("model_development.dashboard.subprocess.Popen", fake_popen)
    _start_worker(storage, record)
    assert (Path(record.run_dir) / "worker.log").exists()
    assert launched["env"]["PYTHONPATH"].split(os.pathsep)[0] == str(
        Path(__file__).resolve().parents[2] / "src"
    )
    assert storage.get(record.id).worker_pid == 123


def test_stop_worker_terminates_running_process(tmp_path: Path, monkeypatch) -> None:
    storage = ExperimentStorage(tmp_path / "experiments.sqlite3")
    record = storage.create_experiment(
        ExperimentConfig(action="train", name="train", data=str(_dataset(tmp_path)))
    )
    storage.set_worker_pid(record.id, 123)
    storage.set_status(record.id, "running")
    killed = []

    if os.name == "nt":
        monkeypatch.setattr(
            "model_development.dashboard.subprocess.run",
            lambda command, **kwargs: killed.append(command),
        )
    else:
        monkeypatch.setattr(
            "model_development.dashboard.os.killpg",
            lambda pid, sig: killed.append([pid, sig]),
        )

    stopped = _stop_worker(storage, storage.get(record.id))

    assert killed
    assert stopped.status == "stopped"
    assert stopped.worker_pid is None


def test_stop_button_opens_confirmation_dialog(tmp_path: Path, monkeypatch) -> None:
    storage = ExperimentStorage(tmp_path / "experiments.sqlite3")
    record = storage.create_experiment(
        ExperimentConfig(action="train", name="train", data=str(_dataset(tmp_path)))
    )
    record = storage.set_status(record.id, "running")
    opened = []

    monkeypatch.setattr(
        "model_development.dashboard.st.button",
        lambda *args, **kwargs: True,
    )
    monkeypatch.setattr(
        "model_development.dashboard._confirm_stop",
        lambda selected_storage, selected_record: opened.append(
            (selected_storage, selected_record.id)
        ),
    )

    _experiment_actions(storage, record, [])

    assert opened == [(storage, record.id)]


def test_progress_uses_percent_for_training_and_tuning(tmp_path: Path) -> None:
    storage = ExperimentStorage(tmp_path / "experiments.sqlite3")
    dataset = str(_dataset(tmp_path))
    training = storage.create_experiment(
        ExperimentConfig(action="train", name="train", data=dataset, epochs=30)
    )
    tuning = storage.create_experiment(
        ExperimentConfig(
            action="tune",
            name="tune",
            data=dataset,
            epochs=50,
            iterations=8,
        )
    )
    checkpoint = tmp_path / "best.pt"
    checkpoint.touch()
    evaluation = storage.create_experiment(
        ExperimentConfig(
            action="evaluate",
            name="evaluate",
            data=dataset,
            weights=str(checkpoint),
        )
    )

    assert _progress_percent(training, completed_steps=10) == "33.33%"
    assert _progress_percent(tuning, completed_steps=3) == "37.5%"
    assert _progress_percent(tuning, completed_steps=0, active_epochs=25) == "6.25%"
    assert _progress_percent(storage.set_status(training.id, "completed"), 10) == "100%"
    assert _progress_percent(storage.set_status(evaluation.id, "completed"), 1) == "—"
