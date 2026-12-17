"""Algorithm-agnostic XRL diagnosis for saved DQN, PPO and SAC models.

Preserves the original thesis questions (Q1 action rationale, Q2 temporal
P&L, Q3 forecast-vs-policy diagnosis) while separating supported analyses.
Q1 currently uses model-agnostic permutation sensitivity, not SHAP. Q3's
perfect-foresight counterfactual is intentionally an explicit future extension:
it requires a causal forecast replay interface and is never run silently.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from analysis.evaluation_recorder import flatten_observation

META_COLUMNS = {'episode', 'step', 'reward', 'action', 'observation',
                'terminated_or_done', 'info', 'timestamp', 'pool_price',
                'soc', 'current_soc', 'energy_flow', 'degradation_cost',
                'grid_cash_flow'}


def build_state_feature_names(state_vars, *, include_soc=True):
    """Build names from the environment's actual configured CSV state vars."""
    names = list(state_vars)
    return (['soc'] + names) if include_soc and (not names or names[0] != 'soc') else names


def permutation_action_sensitivity(model, observations, feature_names, *,
                                   algorithm, seed=17, max_rows=512):
    """Estimate feature influence on deterministic action outputs.

    This is a global permutation-sensitivity diagnostic, not causal attribution
    and not SHAP. Uses the model's own predict() preprocessing path.
    """
    x = np.asarray(observations, dtype=np.float32)
    if x.ndim != 2: raise ValueError('observations must be a 2-D matrix')
    if x.shape[1] != len(feature_names):
        raise ValueError(f'observation width {x.shape[1]} != feature name count {len(feature_names)}')
    if len(x) > max_rows:
        x = x[np.linspace(0, len(x)-1, max_rows, dtype=int)]
    baseline, _ = model.predict(x, deterministic=True)
    baseline = np.asarray(baseline, dtype=float).reshape(len(x), -1)
    rng = np.random.default_rng(seed)
    records = []
    for j, name in enumerate(feature_names):
        permuted = x.copy()
        permuted[:, j] = permuted[rng.permutation(len(x)), j]
        changed, _ = model.predict(permuted, deterministic=True)
        changed = np.asarray(changed, dtype=float).reshape(len(x), -1)
        delta = np.linalg.norm(changed - baseline, axis=1)
        records.append({'feature': name, 'mean_action_change': float(delta.mean()),
                        'p95_action_change': float(np.quantile(delta, .95)),
                        'algorithm': algorithm.upper()})
    return pd.DataFrame(records).sort_values('mean_action_change', ascending=False).reset_index(drop=True)


def diagnose_recording(record_csv, output_dir, *, algorithm, model=None,
                       feature_names=None):
    """Create shared reward/temporal diagnostics and optional Q1 sensitivity."""
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(record_csv)
    if frame.empty: raise ValueError(f'No recorded steps in {record_csv}')
    summary = {
        'algorithm': algorithm.upper(), 'steps': int(len(frame)),
        'total_reward': float(frame['reward'].sum()),
        'mean_reward': float(frame['reward'].mean()),
        'reward_std': float(frame['reward'].std(ddof=0)),
        'negative_reward_steps': int((frame['reward'] < 0).sum()),
        'positive_reward_steps': int((frame['reward'] > 0).sum()),
        'q1_method': 'permutation action sensitivity' if model is not None else 'not run',
        'q3_status': 'not run: causal forecast replay interface required',
    }
    frame['cumulative_reward'] = frame['reward'].cumsum()
    frame.to_csv(out / 'step_diagnostics.csv', index=False)
    # Day grouping is only possible when timestamp is present and parseable.
    if 'timestamp' in frame.columns:
        ts = pd.to_datetime(frame['timestamp'], errors='coerce')
        if ts.notna().any():
            frame['delivery_date'] = ts.dt.date.astype(str)
            daily = frame.groupby('delivery_date', as_index=False).agg(
                reward=('reward', 'sum'), mean_step_reward=('reward', 'mean'),
                steps=('reward', 'size'))
            daily.to_csv(out / 'daily_reward.csv', index=False)
    if model is not None:
        if feature_names is None:
            feature_cols = [c for c in frame.columns if c.startswith('obs::')]
            feature_names = [c.split('obs::', 1)[1] for c in feature_cols]
            observations = frame[feature_cols].to_numpy(dtype=np.float32)
        else:
            observations = np.stack([np.asarray(json.loads(v), dtype=np.float32)
                                     for v in frame['observation']])
        importance = permutation_action_sensitivity(
            model, observations, feature_names, algorithm=algorithm)
        importance.to_csv(out / 'feature_sensitivity.csv', index=False)
        summary['top_features'] = importance.head(10).to_dict(orient='records')
    (out / 'model_diagnostics.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    (out / 'report.md').write_text(
        f"# {algorithm.upper()} XRL diagnostics\n\n"
        f"- Steps: {summary['steps']}\n- Total recorded reward: {summary['total_reward']:.6f}\n"
        f"- Negative-reward steps: {summary['negative_reward_steps']}\n"
        f"- Q1: {summary['q1_method']}\n- Q3: {summary['q3_status']}\n",
        encoding='utf-8')
    return summary
