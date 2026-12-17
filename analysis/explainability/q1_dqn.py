"""Q1 for DQN: permutation sensitivity of Q-values and greedy decisions."""
import numpy as np
import pandas as pd
import torch
from .q1_base import PermutationSensitivity

class DQNActionExplainer(PermutationSensitivity):
    def __init__(self, model, feature_names, action_labels=None, **kwargs):
        super().__init__(feature_names, **kwargs)
        self.model, self.action_labels = model, action_labels
        self.model.policy.set_training_mode(False)

    def q_values(self, observations):
        tensor, _ = self.model.policy.obs_to_tensor(np.asarray(observations, dtype=np.float32))
        with torch.no_grad():
            q = self.model.policy.q_net(tensor)
        return q.detach().cpu().numpy()

    def explain(self, observations):
        x = self._sample(observations)
        base = self.q_values(x)
        base_action = base.argmax(axis=1)
        rows = []
        for name, xp in self._permutations(x):
            q = self.q_values(xp)
            rows.append({"algorithm":"DQN", "feature":name,
                "mean_absolute_q_change":float(np.abs(q-base).mean()),
                "mean_q_vector_l2_change":float(self._delta(q,base).mean()),
                "greedy_action_change_rate":float(np.mean(q.argmax(axis=1)!=base_action)),
                "n_observations":len(x), "method":"permutation_q_value_sensitivity"})
        return pd.DataFrame(rows).sort_values("mean_absolute_q_change", ascending=False).reset_index(drop=True)

    def explain_local(self, observation):
        q = self.q_values(np.asarray(observation, dtype=np.float32).reshape(1,-1))[0]
        action = int(q.argmax())
        return {"q_values":q, "greedy_action_index":action,
                "greedy_action_label":self.action_labels[action] if self.action_labels is not None else action}
