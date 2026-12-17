"""Unit tests for the classifier-augmented dataset schema audit.

Run from the repository root with:
    pytest -q analysis/explainability/tests/test_dataset_audit.py

These tests use small temporary CSV fixtures; they do not depend on the
research datasets or train/evaluation checkpoints.
"""
import pandas as pd
import pytest

from analysis.explainability.dataset_audit import audit_classifier_splits


BASE_FEATURES = [
    "soc",
    "DAM_t1",
    "spike_probability",
    "crash_probability",
]


def _write_csv(path, columns):
    pd.DataFrame({name: [0.0, 1.0] for name in columns}).to_csv(path, index=False)
    return path


def test_accepts_all_splits_with_classifier_probabilities_and_training_labels(tmp_path):
    train = _write_csv(
        tmp_path / "train.csv",
        BASE_FEATURES + ["spike", "crash"],
    )
    validation = _write_csv(tmp_path / "validation.csv", BASE_FEATURES)
    test = _write_csv(tmp_path / "test.csv", BASE_FEATURES)

    report = audit_classifier_splits(train, validation, test, BASE_FEATURES)

    assert set(report) == {"train", "validation", "test"}
    assert report["train"]["target_labels_in_dataset"] == ["crash", "spike"]
    assert report["validation"]["target_labels_in_dataset"] == []
    assert report["test"]["target_labels_in_dataset"] == []


def test_rejects_missing_classifier_probability_in_a_split(tmp_path):
    train = _write_csv(tmp_path / "train.csv", BASE_FEATURES)
    validation = _write_csv(
        tmp_path / "validation.csv",
        ["soc", "DAM_t1", "spike_probability"],
    )
    test = _write_csv(tmp_path / "test.csv", BASE_FEATURES)

    with pytest.raises(ValueError, match="missing policy features"):
        audit_classifier_splits(train, validation, test, BASE_FEATURES)


def test_rejects_target_labels_as_policy_features(tmp_path):
    train = _write_csv(tmp_path / "train.csv", BASE_FEATURES + ["spike", "crash"])
    validation = _write_csv(tmp_path / "validation.csv", BASE_FEATURES)
    test = _write_csv(tmp_path / "test.csv", BASE_FEATURES)

    with pytest.raises(ValueError, match="Target labels cannot be policy observations"):
        audit_classifier_splits(
            train, validation, test, BASE_FEATURES + ["spike"]
        )


def test_rejects_duplicate_policy_feature_names(tmp_path):
    train = _write_csv(tmp_path / "train.csv", BASE_FEATURES)
    validation = _write_csv(tmp_path / "validation.csv", BASE_FEATURES)
    test = _write_csv(tmp_path / "test.csv", BASE_FEATURES)

    with pytest.raises(ValueError, match="duplicates"):
        audit_classifier_splits(
            train, validation, test, BASE_FEATURES + ["DAM_t1"]
        )


def test_csv_column_order_does_not_change_feature_validation(tmp_path):
    train = _write_csv(tmp_path / "train.csv", BASE_FEATURES)
    validation = _write_csv(
        tmp_path / "validation.csv", list(reversed(BASE_FEATURES))
    )
    test = _write_csv(
        tmp_path / "test.csv", ["DAM_t1", "crash_probability", "soc", "spike_probability"]
    )

    report = audit_classifier_splits(train, validation, test, BASE_FEATURES)

    assert report["validation"]["n_policy_features"] == len(BASE_FEATURES)
    assert report["test"]["n_policy_features"] == len(BASE_FEATURES)
