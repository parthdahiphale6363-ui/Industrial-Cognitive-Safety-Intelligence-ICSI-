import json
import sys
from unittest.mock import MagicMock

import pytest

sys.path.insert(0, "training")
from evaluate import evaluate_model, update_best_score


def test_evaluate_model_meets_floor_and_passes(tmp_path):
    mock_metrics = MagicMock()
    mock_metrics.box.map = 0.65
    mock_metrics.box.map50 = 0.85

    mock_model_instance = MagicMock()
    mock_model_instance.val.return_value = mock_metrics

    score, summary = evaluate_model(
        model_path="dummy.pt",
        data_yaml="dummy_data.yaml",
        conf_floor=0.50,
        best_score_path=None,
        model_loader=lambda p: mock_model_instance,
    )
    assert score == 0.65
    assert summary["map50_95"] == 0.65
    assert summary["meets_floor"] is True


def test_evaluate_model_fails_below_floor(tmp_path):
    mock_metrics = MagicMock()
    mock_metrics.box.map = 0.42
    mock_metrics.box.map50 = 0.60

    mock_model_instance = MagicMock()
    mock_model_instance.val.return_value = mock_metrics

    with pytest.raises(ValueError, match=r"below floor"):
        evaluate_model(
            model_path="dummy.pt",
            data_yaml="dummy_data.yaml",
            conf_floor=0.50,
            best_score_path=None,
            model_loader=lambda p: mock_model_instance,
        )


def test_evaluate_model_regression_check(tmp_path):
    best_score_file = tmp_path / "best_score.json"
    with open(best_score_file, "w", encoding="utf-8") as f:
        json.dump({"map50_95": 0.70, "model_path": "prev_best.pt"}, f)

    mock_metrics = MagicMock()
    mock_metrics.box.map = 0.60  # Above 0.50 floor, but lower than 0.70 previous best
    mock_metrics.box.map50 = 0.80

    mock_model_instance = MagicMock()
    mock_model_instance.val.return_value = mock_metrics

    with pytest.raises(ValueError, match=r"Regression detected"):
        evaluate_model(
            model_path="dummy.pt",
            data_yaml="dummy_data.yaml",
            conf_floor=0.50,
            best_score_path=str(best_score_file),
            model_loader=lambda p: mock_model_instance,
        )


def test_evaluate_model_no_regression_and_update(tmp_path):
    best_score_file = tmp_path / "best_score.json"
    with open(best_score_file, "w", encoding="utf-8") as f:
        json.dump({"map50_95": 0.60, "model_path": "prev_best.pt"}, f)

    mock_metrics = MagicMock()
    mock_metrics.box.map = 0.75
    mock_metrics.box.map50 = 0.90

    mock_model_instance = MagicMock()
    mock_model_instance.val.return_value = mock_metrics

    score, summary = evaluate_model(
        model_path="new_best.pt",
        data_yaml="dummy_data.yaml",
        conf_floor=0.50,
        best_score_path=str(best_score_file),
        model_loader=lambda p: mock_model_instance,
    )
    assert score == 0.75
    update_best_score(score, "new_best.pt", best_score_path=str(best_score_file))

    with open(best_score_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    assert data["map50_95"] == 0.75
    assert data["model_path"] == "new_best.pt"
