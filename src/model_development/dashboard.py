"""Small Streamlit UI for YOLO experiments."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
from pathlib import Path
from typing import Any

import streamlit as st

from model_development.config import (
    MODEL_FAMILIES,
    MODEL_SCALES,
    ExperimentConfig,
    available_devices,
    load_hyperparameters,
    validate_device_available,
)
from model_development.metrics import current_tuning_epochs, sync_metrics
from model_development.storage import ExperimentRecord, ExperimentStorage

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATABASE_PATH = PROJECT_ROOT / "runs" / "experiments.sqlite3"
COCO8_YAML = PROJECT_ROOT / "data" / "tuning" / "coco8" / "coco8.yaml"


def _start_worker(storage: ExperimentStorage, record: ExperimentRecord) -> None:
    log_path = Path(record.run_dir) / "worker.log"
    command = [
        sys.executable,
        "-u",
        "-m",
        "model_development.worker",
        str(storage.path),
        record.id,
    ]
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        part for part in (str(PROJECT_ROOT / "src"), env.get("PYTHONPATH")) if part
    )
    try:
        with log_path.open("a", encoding="utf-8") as log:
            launch_options = (
                {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
                if os.name == "nt"
                else {"start_new_session": True}
            )
            process = subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                cwd=PROJECT_ROOT,
                env=env,
                **launch_options,
            )
        storage.set_worker_pid(record.id, process.pid)
    except OSError as exc:
        storage.set_status(record.id, "failed", str(exc))
        raise


def _stop_worker(storage: ExperimentStorage, record: ExperimentRecord) -> ExperimentRecord:
    if record.status not in {"starting", "running"}:
        raise ValueError(f"Cannot stop an experiment with status '{record.status}'")
    if record.worker_pid is None:
        raise RuntimeError("This experiment has no recorded worker process")

    try:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/PID", str(record.worker_pid), "/T", "/F"],
                check=True,
                capture_output=True,
                text=True,
            )
        else:
            os.killpg(record.worker_pid, signal.SIGTERM)
    except (ProcessLookupError, subprocess.CalledProcessError) as exc:
        raise RuntimeError("The experiment process is no longer running") from exc

    storage.set_worker_pid(record.id, None)
    return storage.set_status(record.id, "stopped")


@st.dialog("Stop experiment?")
def _confirm_stop(storage: ExperimentStorage, record: ExperimentRecord) -> None:
    st.warning(
        f"Are you sure you want to stop {record.name}? "
        "Any progress that has not been saved may be lost."
    )
    cancel, confirm = st.columns(2)
    if cancel.button("Cancel", key=f"cancel-stop-{record.id}", width='stretch'):
        st.rerun()
    if confirm.button(
        "Stop experiment",
        key=f"confirm-stop-{record.id}",
        type="primary",
        width='stretch'
    ):
        try:
            _stop_worker(storage, record)
            st.success(f"Stopped {record.name}")
            st.rerun()
        except Exception as exc:  # noqa: BLE001 - show process errors in the UI
            st.error(str(exc))


def _create_and_start(storage: ExperimentStorage, config: ExperimentConfig) -> ExperimentRecord:
    validate_device_available(config.device)
    record = storage.create_experiment(config)
    _start_worker(storage, record)
    return record


def _metric_kind(record: ExperimentRecord) -> str:
    return {"train": "epoch", "tune": "trial", "evaluate": "evaluation"}[record.action]


def _best_fitness(rows: list[dict[str, Any]]) -> float | None:
    scores = [row["fitness"] for row in rows if isinstance(row.get("fitness"), (int, float))]
    return max(scores) if scores else None


def _progress_percent(
    record: ExperimentRecord, completed_steps: int, active_epochs: int = 0
) -> str:
    if record.action not in {"train", "tune"}:
        return "—"
    if record.status == "completed":
        return "100%"
    if record.action == "train":
        completed_work = completed_steps
        total_work = record.config["epochs"]
    else:
        completed_work = completed_steps * record.config["epochs"] + active_epochs
        total_work = record.config["epochs"] * record.config["iterations"]
    percentage = min(100 * completed_work / total_work, 100)
    return f"{percentage:.2f}".rstrip("0").rstrip(".") + "%"


def _promoted_config(record: ExperimentRecord, trial: dict[str, Any]) -> ExperimentConfig:
    source = ExperimentConfig.from_dict(record.config)
    return ExperimentConfig(
        action="train",
        name=f"{source.name} final",
        data=source.data,
        description=source.description,
        model=source.model,
        scale=source.scale,
        device=source.device,
        imgsz=source.imgsz,
        batch=source.batch,
        epochs=300,
        hyperparameters=trial.get("hyperparameters", {}),
    )


def _evaluation_config(
    record: ExperimentRecord, checkpoint: str, split: str
) -> ExperimentConfig:
    source = ExperimentConfig.from_dict(record.config)
    return ExperimentConfig(
        action="evaluate",
        name=f"{source.name} {split}",
        data=source.data,
        model=source.model,
        scale=source.scale,
        device=source.device,
        imgsz=source.imgsz,
        batch=source.batch,
        split=split,
        weights=checkpoint,
    )


def _new_experiment_page(storage: ExperimentStorage) -> None:
    st.header("New experiment")
    action = st.radio("Experiment type", ["train", "tune"], horizontal=True)
    model = st.selectbox("Model", MODEL_FAMILIES, format_func=MODEL_FAMILIES.get)

    with st.form("new-experiment"):
        name = st.text_input("Experiment name", value=f"YOLO {action}")
        description = st.text_input(
            "Description", placeholder="What is this experiment testing?"
        )
        default_data = (
            COCO8_YAML if COCO8_YAML.is_file() else PROJECT_ROOT / "data" / "dataset.yaml"
        )
        data = st.text_input("Dataset YAML", value=str(default_data))
        hyperparameters_path = st.text_input(
            "Hyperparameters YAML (optional)",
            help="Use a tuning output such as runs/<experiment>/tune/best_hyperparameters.yaml",
        )
        left, right = st.columns(2)
        scale = left.selectbox("Model scale", MODEL_SCALES)
        device = right.selectbox(
            "Device",
            available_devices(),
            format_func=lambda value: "CPU" if value == "cpu" else f"GPU {value}",
        )

        first, second, third = st.columns(3)
        imgsz = first.number_input("Image size", min_value=320, value=640)
        batch = second.number_input("Batch", min_value=1, value=4)
        default_epochs = 30
        epochs = third.number_input("Epochs", min_value=1, value=default_epochs)
        iterations = 10
        if action == "tune":
            iterations = st.number_input("Tuning iterations", min_value=1, value=10)
        submitted = st.form_submit_button("Start experiment", type="primary")

    if not submitted:
        return

    try:
        config = ExperimentConfig(
            action=action,
            name=name,
            data=str(Path(data).expanduser().resolve()),
            description=description,
            model=model,
            scale=scale,
            device=device,
            imgsz=int(imgsz),
            batch=int(batch),
            epochs=int(epochs),
            iterations=int(iterations),
            hyperparameters=(
                load_hyperparameters(hyperparameters_path)
                if hyperparameters_path.strip()
                else {}
            ),
        )
        record = _create_and_start(storage, config)
        st.success(f"Started {record.name} ({record.id})")
    except Exception as exc:  # noqa: BLE001 - show input and launch errors in the UI
        st.error(str(exc))


def _show_metrics(rows: list[dict[str, Any]]) -> None:
    if not rows:
        st.info("No metrics have been written yet.")
        return
    st.dataframe(rows, hide_index=True, width='stretch')
    chart_columns = [
        key
        for key in (
            "fitness",
            "map50_95",
            "map50",
            "precision",
            "recall",
            "mask_map50_95",
            "mask_map50",
        )
        if any(key in row for row in rows)
    ]
    if len(rows) > 1 and chart_columns:
        st.line_chart(rows, x="step", y=chart_columns)


def _experiment_actions(
    storage: ExperimentStorage, record: ExperimentRecord, rows: list[dict[str, Any]]
) -> None:
    if record.status in {"starting", "running"}:
        if st.button("Stop experiment", type="primary", key=f"open-stop-{record.id}"):
            _confirm_stop(storage, record)
        return

    if record.status != "completed":
        return

    if record.action == "tune":
        scored = [row for row in rows if isinstance(row.get("fitness"), (int, float))]
        if scored and st.button("Train with best settings"):
            best = max(scored, key=lambda row: row["fitness"])
            try:
                promoted = _create_and_start(storage, _promoted_config(record, best))
                st.success(f"Started {promoted.name}")
            except Exception as exc:  # noqa: BLE001 - show workflow errors in the UI
                st.error(str(exc))

    if record.action == "train" and record.best_checkpoint:
        split = st.radio("Evaluation split", ["test", "val"], horizontal=True)
        if st.button("Evaluate checkpoint"):
            try:
                config = _evaluation_config(record, record.best_checkpoint, split)
                evaluation = _create_and_start(storage, config)
                st.success(f"Started {evaluation.name}")
            except Exception as exc:  # noqa: BLE001 - show workflow errors in the UI
                st.error(str(exc))


def _experiments_page(storage: ExperimentStorage) -> None:
    st.header("Experiments")
    records = storage.list()
    if not records:
        st.info("No experiments have been created yet.")
        return

    table = []
    for record in records:
        if record.status in {"starting", "running"}:
            record = sync_metrics(storage, record)
        rows = storage.metrics(record.id, _metric_kind(record))
        active_epochs = (
            current_tuning_epochs(record)
            if record.action == "tune" and record.status != "completed"
            else 0
        )
        table.append(
            {
                "name": record.name,
                "type": record.action,
                "model": MODEL_FAMILIES[record.model],
                "scale": record.scale,
                "status": record.status,
                "export": record.export_status,
                "device": record.device,
                "progress": _progress_percent(record, len(rows), active_epochs),
                "best fitness": _best_fitness(rows),
                "created": record.created_at,
            }
        )
    st.dataframe(table, hide_index=True, width='stretch')

    labels = {
        record.id: f"{record.name} · {MODEL_FAMILIES[record.model]} ({record.scale}) · {record.status}"
        for record in records
    }
    selected_id = st.selectbox("Experiment", list(labels), format_func=labels.get)
    record = storage.get(selected_id)
    rows = storage.metrics(record.id, _metric_kind(record))

    st.subheader(record.name)
    st.caption(
        f"Status: {record.status} · Model: {MODEL_FAMILIES[record.model]} ({record.scale}) "
        f"· Device: {record.device}"
    )
    if record.error:
        st.error(record.error)
    if record.export_error:
        st.warning(f"Model export failed: {record.export_error}")
    _show_metrics(rows)
    _experiment_actions(storage, record, rows)

    artifacts = {
        "best.pt": record.best_checkpoint,
        "best.onnx": record.best_onnx,
        "best.engine": record.best_engine,
    }
    if any(artifacts.values()):
        with st.expander("Model artifacts"):
            st.caption(f"Export status: {record.export_status}")
            for name, path in artifacts.items():
                if path:
                    st.code(f"{name}: {path}")

    with st.expander("Configuration"):
        st.json(record.config)
    log_path = Path(record.run_dir) / "worker.log"
    if log_path.exists():
        with st.expander("Worker log"):
            st.code(log_path.read_text(encoding="utf-8", errors="replace")[-12000:])


def main() -> None:
    st.set_page_config(page_title="EdgeAI Experiments", page_icon="", layout="wide")
    st.title("EdgeAI YOLO Experiments")
    storage = ExperimentStorage(DATABASE_PATH)
    page = st.sidebar.radio("Workspace", ["New Experiment", "Experiments"])
    st.sidebar.button("Refresh")

    if page == "New Experiment":
        _new_experiment_page(storage)
    else:
        _experiments_page(storage)


if __name__ == "__main__":
    main()
