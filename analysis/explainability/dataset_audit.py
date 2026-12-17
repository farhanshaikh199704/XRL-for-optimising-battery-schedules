"""Dataset/schema checks for the classifier-augmented battery-RL splits."""
from pathlib import Path
import pandas as pd

TARGET_LABELS = {"spike", "crash"}
CLASSIFIER_INPUTS = {"spike_probability", "crash_probability"}

def audit_classifier_splits(train_path, validation_path, test_path, policy_features):
    policy_features = list(policy_features)
    if len(policy_features) != len(set(policy_features)):
        raise ValueError("Policy feature list contains duplicates.")
    leaked = TARGET_LABELS.intersection(policy_features)
    if leaked:
        raise ValueError(f"Target labels cannot be policy observations: {sorted(leaked)}")
    missing_probabilities = CLASSIFIER_INPUTS - set(policy_features)
    if missing_probabilities:
        raise ValueError(f"Classifier-augmented policy schema must include: {sorted(missing_probabilities)}")
    result = {}
    for split, path in (("train", train_path), ("validation", validation_path), ("test", test_path)):
        columns = pd.read_csv(path, nrows=0).columns.tolist()
        missing = sorted(set(policy_features) - set(columns))
        if missing:
            raise ValueError(f"{split} split is missing policy features: {missing}")
        result[split] = {
            "file": str(path), "n_columns": len(columns),
            "n_policy_features": len(policy_features),
            "classifier_probability_inputs": sorted(CLASSIFIER_INPUTS),
            "target_labels_in_dataset": sorted(TARGET_LABELS.intersection(columns)),
            "target_labels_used_as_observations": [],
        }
    return result
