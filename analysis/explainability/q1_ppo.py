"""Q1 for PPO: policy-output, distribution-parameter and value sensitivity."""
import numpy as np
import pandas as pd
import torch
from .q1_base import PermutationSensitivity

class PPOPolicyExplainer(PermutationSensitivity):
    def __init__(self, model, feature_names, **kwargs):
        super().__init__(feature_names, **kwargs)
        self.model = model
        self.model.policy.set_training_mode(False)

    def _tensor(self, x):
        return self.model.policy.obs_to_tensor(np.asarray(x,dtype=np.float32))[0]

    def _outputs(self, x):
        actions, _ = self.model.predict(x, deterministic=True)
        tensor = self._tensor(x)
        with torch.no_grad():
            dist = self.model.policy.get_distribution(tensor).distribution
            mean = dist.mean.detach().cpu().numpy()
            std = getattr(dist, "stddev", None)
            std = std.detach().cpu().numpy() if std is not None else None
            value = self.model.policy.predict_values(tensor).detach().cpu().numpy().reshape(-1)
        return np.asarray(actions).reshape(len(x),-1), mean, std, value

    def explain(self, observations):
        x = self._sample(observations)
        a0,m0,s0,v0 = self._outputs(x)
        rows=[]
        for name,xp in self._permutations(x):
            a,m,s,v=self._outputs(xp)
            row={"algorithm":"PPO","feature":name,
                 "mean_deterministic_action_change":float(self._delta(a,a0).mean()),
                 "mean_policy_mean_change":float(self._delta(m,m0).mean()),
                 "mean_absolute_value_change":float(np.abs(v-v0).mean()),
                 "n_observations":len(x),"method":"permutation_policy_value_sensitivity"}
            if s is not None and s0 is not None:
                row["mean_policy_std_change"]=float(self._delta(s,s0).mean())
            rows.append(row)
        return pd.DataFrame(rows).sort_values("mean_deterministic_action_change",ascending=False).reset_index(drop=True)
