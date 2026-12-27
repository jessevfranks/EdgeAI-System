from pathlib import Path

import pytest

from model_development.metrics import (
    current_tuning_epochs,
    normalize_metrics,
    read_results_csv,
    read_tune_ndjson,
)
from model_development.config import ExperimentConfig
from model_development.storage import ExperimentStorage


def test_normalize_detection_metrics_and_fitness() -> None:
    metrics = normalize_metrics(
        {
            "metrics/precision(B)": "0.8",
            "metrics/recall(B)": "0.5",
            "metrics/mAP50(B)": "0.7",
            "metrics/mAP50-95(B)": "0.4",
        }
    )
    assert metrics["precision"] == 0.8
    assert metrics["f1"] == 2 * 0.8 * 0.5 / 1.3
    assert metrics["fitness"] == pytest.approx(0.43)


def test_normalize_segmentation_metrics() -> None:
    metrics = normalize_metrics(
        {
            "metrics/precision(M)": "0.75",
            "metrics/recall(M)": "0.6",
            "metrics/mAP50(M)": "0.65",
            "metrics/mAP50-95(M)": "0.45",
        }
    )

    assert metrics == {
        "mask_precision": 0.75,
        "mask_recall": 0.6,
        "mask_map50": 0.65,
        "mask_map50_95": 0.45,
    }


def test_results_csv_tolerates_headers_and_rows(tmp_path: Path) -> None:
    source = tmp_path / "results.csv"
    source.write_text(
        " epoch, metrics/precision(B), metrics/mAP50-95(B)\n1,0.7,0.4\n2,0.8,0.5\n",
        encoding="utf-8",
    )
    rows = read_results_csv(source)
    assert [row["epoch"] for row in rows] == [1, 2]
    assert rows[-1]["map50_95"] == 0.5


def test_ndjson_skips_partial_line_and_keeps_complete_trials(tmp_path: Path) -> None:
    source = tmp_path / "tune_results.ndjson"
    source.write_text(
        '{"iteration":1,"fitness":0.4,"hyperparameters":{"lr0":0.01},'
        '"datasets":{"data":{"metrics/mAP50-95(B)":0.4}}}\n{"iteration":2',
        encoding="utf-8",
    )
    trials = read_tune_ndjson(source)
    assert len(trials) == 1
    assert trials[0]["fitness"] == 0.4
    assert trials[0]["map50_95"] == 0.4


def test_current_tuning_epochs_only_counts_an_unfinished_iteration(tmp_path: Path) -> None:
    dataset = tmp_path / "dataset.yaml"
    dataset.write_text("train: train\nval: val\nnames: [target]\n", encoding="utf-8")
    storage = ExperimentStorage(tmp_path / "experiments.sqlite3")
    record = storage.create_experiment(
        ExperimentConfig(
            action="tune", name="tune", data=str(dataset), epochs=50, iterations=8
        )
    )
    results = Path(record.run_dir) / "multitrain" / "results.csv"
    results.parent.mkdir()
    results.write_text(
        "epoch,fitness\n" + "".join(f"{epoch},0.5\n" for epoch in range(1, 26)),
        encoding="utf-8",
    )

    assert current_tuning_epochs(record) == 25

    tune_results = Path(record.run_dir) / "tune" / "tune_results.ndjson"
    tune_results.parent.mkdir()
    tune_results.write_text('{"iteration": 1}\n', encoding="utf-8")
    tune_results.touch()

    assert current_tuning_epochs(record) == 0
