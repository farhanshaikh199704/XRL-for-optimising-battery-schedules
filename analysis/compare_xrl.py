
from pathlib import Path
import json
import pandas as pd
import numpy as np

ROOT = Path("xrl_results")
OUTPUT = ROOT / "xrl_comparison"

OUTPUT.mkdir(parents=True, exist_ok=True)

records = []
feature_records = []

for summary_file in ROOT.glob("**/episode_00/xrl_episode_summary.json"):
    run_dir = summary_file.parent.parent
    episode_dir = summary_file.parent

    with open(summary_file, encoding="utf-8") as f:
        summary = json.load(f)

    recording = summary.get("recording", {})
    q2 = summary.get("q2", {})

    metadata_file = run_dir / "run_metadata.json"
    metadata = {}
    if metadata_file.exists():
        with open(metadata_file, encoding="utf-8") as f:
            metadata = json.load(f)

    records.append({
        "experiment": run_dir.parent.parent.name,
        "algorithm": metadata.get("algorithm", "unknown"),
        "run": run_dir.name,
        "split": metadata.get("split", "unknown"),
        "checkpoint_type": metadata.get("checkpoint_type", "unknown"),
        "observation_dimension": recording.get(
            "observation_dimension"
        ),
        "steps": recording.get("steps"),
        "total_reward": recording.get("total_reward"),
        "mean_step_reward": recording.get("mean_step_reward"),
        "negative_reward_steps": q2.get("negative_reward_steps"),
        "positive_reward_steps": q2.get("positive_reward_steps"),
    })

    for feature in summary.get("q1_top_features", []):
        feature_records.append({
            "experiment": run_dir.parent.parent.name,
            "run": run_dir.name,
            **feature
        })

# Save run-level results
results = pd.DataFrame(records)

if results.empty:
    raise RuntimeError("No XRL episode summaries found in xrl_results.")

results.to_csv(OUTPUT / "all_run_results.csv", index=False)

# Aggregate across seeds
aggregate = (
    results.groupby(["experiment", "algorithm", "split"])
    .agg(
        n_runs=("total_reward", "count"),
        mean_reward=("total_reward", "mean"),
        std_reward=("total_reward", "std"),
        min_reward=("total_reward", "min"),
        max_reward=("total_reward", "max"),
        mean_step_reward=("mean_step_reward", "mean"),
        mean_steps=("steps", "mean"),
    )
    .reset_index()
)

aggregate.to_csv(OUTPUT / "experiment_comparison.csv", index=False)

# Save Q1 feature sensitivity results
if feature_records:
    features = pd.DataFrame(feature_records)
    features.to_csv(
        OUTPUT / "q1_feature_sensitivity_all_runs.csv",
        index=False
    )

    q1_aggregate = (
        features.groupby(["experiment", "feature"])
        .agg(
            mean_action_change=(
                "mean_deterministic_action_change", "mean"
            ),
            std_action_change=(
                "mean_deterministic_action_change", "std"
            ),
            mean_policy_change=(
                "mean_policy_mean_change", "mean"
            ),
            mean_value_change=(
                "mean_absolute_value_change", "mean"
            ),
            runs=("run", "nunique"),
        )
        .reset_index()
        .sort_values(
            ["experiment", "mean_action_change"],
            ascending=[True, False]
        )
    )

    q1_aggregate.to_csv(
        OUTPUT / "q1_feature_sensitivity_summary.csv",
        index=False
    )

print("\n=== RUN-LEVEL RESULTS ===")
print(results.to_string(index=False))

print("\n=== EXPERIMENT COMPARISON ===")
print(aggregate.to_string(index=False))

print("\n=== TOP Q1 FEATURES ===")
if feature_records:
    print(q1_aggregate.groupby("experiment").head(10).to_string(index=False))

print(f"\nReports saved in: {OUTPUT.resolve()}")
