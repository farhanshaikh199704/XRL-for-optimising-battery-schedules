import json
import numpy as np
import pandas as pd
from analysis.evaluation_recorder import record_episode
from main.explainability import diagnose_recording, permutation_action_sensitivity


class FakeEnv:
    def __init__(self): self.i = 0
    def reset(self): self.i = 0; return np.array([0., 1.], dtype=np.float32), {}
    def step(self, action):
        self.i += 1
        return np.array([self.i, 1.], dtype=np.float32), 1.0, self.i >= 3, False, {'timestamp': f'2025-01-0{self.i}T00:00:00'}


class FakeModel:
    def predict(self, obs, deterministic=True):
        x = np.asarray(obs)
        if x.ndim == 1:
            x = x.reshape(1, -1)
        return (x[:, :1] * .1).astype(np.float32), None


def test_record_and_diagnose(tmp_path):
    model = FakeModel()
    summary = record_episode(model, FakeEnv(), tmp_path, algorithm='sac', feature_names=['f1', 'f2'])
    assert summary['steps'] == 3
    csv_path = tmp_path / 'sac_episode_000.csv'
    result = diagnose_recording(csv_path, tmp_path / 'xrl', algorithm='sac', model=model, feature_names=['f1', 'f2'])
    assert result['steps'] == 3
    assert (tmp_path / 'xrl' / 'feature_sensitivity.csv').exists()
    assert result['q3_status'].startswith('not run')


def test_permutation_sensitivity_shape():
    result = permutation_action_sensitivity(FakeModel(), np.array([[0., 1.], [1., 1.], [2., 1.]]), ['a', 'b'], algorithm='ppo')
    assert list(result.columns) == ['feature', 'mean_action_change', 'p95_action_change', 'algorithm']
