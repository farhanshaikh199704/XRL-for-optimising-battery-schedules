"""Global permutation sensitivity; this is not SHAP or causal attribution."""
import numpy as np
from .common import validate_observation_matrix

class PermutationSensitivity:
    def __init__(self, feature_names, max_observations=512, random_state=17):
        self.feature_names = list(feature_names)
        self.max_observations = int(max_observations)
        self.random_state = int(random_state)

    def _sample(self, observations):
        x = validate_observation_matrix(observations, self.feature_names)
        if len(x) > self.max_observations:
            x = x[np.linspace(0, len(x)-1, self.max_observations, dtype=int)]
        return x

    def _permutations(self, x):
        rng = np.random.default_rng(self.random_state)
        for j, name in enumerate(self.feature_names):
            xp = x.copy()
            xp[:, j] = xp[rng.permutation(len(x)), j]
            yield name, xp

    @staticmethod
    def _delta(a, b):
        a, b = np.asarray(a).reshape(len(a), -1), np.asarray(b).reshape(len(b), -1)
        return np.linalg.norm(a-b, axis=1)
